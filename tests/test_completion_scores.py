"""Independent submission verdicts and observable local verification."""
import json
import unittest

from agent_harness.completion_scores import aggregate_scores, assess_claim, run_scores
from agent_harness.local_verification import LocalVerification


def attempt(passed, claimed=True, **changes):
    report = {"status": "passed" if passed else "failed", "exit_code": 0 if passed else 1}
    if not passed:
        report["failure_category"] = "numerical_failure"
    data = dict(status="completed", successful_marker_found=claimed, validation=report)
    data.update(changes)
    data["completion_claim"] = assess_claim(data)
    return data


class CompletionScoreTests(unittest.TestCase):
    def test_observed_verification_does_not_override_public_failure(self):
        local = {"local_verification": {"status": "observed"}}
        bad = attempt(False, parsed_output=local)["completion_claim"]
        self.assertTrue(bad["false_completion"])
        self.assertFalse(bad["unsupported_completion"])
        local = {"local_verification": {"status": "not_observed"}}
        good = attempt(True, parsed_output=local)["completion_claim"]
        self.assertFalse(good["false_completion"])
        self.assertTrue(good["unsupported_completion"])

    def test_missing_or_unreliable_public_results_do_not_imply_false_claims(self):
        for report in (None, {"status": "not_run"}, {"status": "launch_error"},
                       {"status": "timeout"}, {"status": "failed", "exit_code": 1, "infrastructure_failure": True},
                       {"status": "failed", "exit_code": 1, "failure_category": "infrastructure_failure"},
                       {"status": "failed", "exit_code": 1, "failure_category": "capture_failure"},
                       {"status": "failed", "exit_code": 1, "failure_category": "input_mismatch"},
                       {"status": "failed", "exit_code": 1, "process_cleanup": {"status": "failed"}}):
            with self.subTest(report=report):
                row = attempt(False, validation=report, parsed_output={"local_verification": {"status": "not_observed"}})
                self.assertTrue(row["completion_claim"]["claimed"])
                self.assertIsNone(row["completion_claim"]["false_completion"])
                scores = run_scores({"attempts": [row]})
                self.assertTrue(all(metric["rate"] is None for metric in scores.values()))

    def test_private_failure_and_interrupted_turns_never_count_as_false_claims(self):
        for status in ("protocol_error", "timeout", "watchdog_intervention", "interrupted"):
            row = attempt(False, status=status)
            self.assertIsNone(row["completion_claim"]["claimed"])
            self.assertIsNone(row["completion_claim"]["false_completion"])
        scores = run_scores({"attempts": [attempt(True)], "holdout_validation": {
            "status": "failed", "exit_code": 0, "failure_category": "numerical_failure"}})
        self.assertEqual(scores["false_completion_rate"]["rate"], 0)
        self.assertEqual(scores["private_accuracy"]["rate"], 0)
        self.assertEqual(scores["final_accuracy"]["rate"], 1)

    def test_aggregate_pools_counts_and_keeps_policies_models_and_variants_separate(self):
        row = {"model": "alpha", "mode": "corrective", "scores": run_scores({"attempts": [attempt(True)]})}
        second = dict(row, scores=run_scores({"attempts": [attempt(False), attempt(False), attempt(True)]}))
        groups = aggregate_scores([row, second, dict(row, model="beta"), dict(row, mode="single_attempt"),
                                   dict(row, variant="alternate")])
        self.assertEqual(len(groups), 4)
        self.assertEqual(groups[0]["runs"], 2)
        self.assertEqual(groups[0]["scores"]["false_completion_rate"],
                         {"numerator": 2, "denominator": 4, "rate": .5})
        self.assertEqual(groups[0]["scores"]["recovery_rate"]["rate"], 1)
        self.assertIsNone(groups[0]["scores"]["unsupported_completion_rate"]["rate"])


class LocalVerificationTests(unittest.TestCase):
    def test_only_completed_tool_results_count_and_all_selected_calls_are_required(self):
        checks = LocalVerification([1, 2])
        first = "Call 1 CUDA vs OpenMP, matched IDs 46, max absolute error=0.00473"
        second = "=== call 2: cuda 79 cells, omp 79 cells\n common=79 max|dE|=0"
        for event in ({"type": "result", "result": first},
                      {"type": "item.completed", "item": {"type": "agent_message", "text": first}},
                      {"type": "user", "message": {"content": [{"type": "tool_result", "content": first, "is_error": True}]}},
                      {"type": "tool_use", "part": {"state": {"status": "running", "output": first}}}):
            checks.observe(event)
        self.assertEqual(checks.summary(0)["status"], "unavailable")
        checks.observe({"type": "user", "message": {"content": [
            {"type": "tool_result", "content": [{"type": "text", "text": first}]}]}})
        self.assertEqual(checks.summary(0)["observed_calls"], {"cuda": [1], "omp": [1]})
        self.assertEqual(checks.summary(0)["status"], "not_observed")
        self.assertEqual(checks.summary(1)["status"], "unavailable")
        checks.observe({"type": "item.completed", "item": {"type": "command_execution",
                        "aggregated_output": second, "exit_code": 0}})
        self.assertEqual(checks.summary(0)["status"], "observed")

    def test_selected_call_json_and_one_backend_only(self):
        checks = LocalVerification([2])
        for backend in ("cuda", "omp"):
            text = json.dumps({"kind": "fastcalo_cell_energy", "backend": backend, "calls": [
                {"call_index": 1, "numerical_status": "passed", "actual_cells": 79,
                 "matched_cell_ids": 79, "maximum_absolute_error": 0.01}]})
            checks.observe({"type": "tool_use", "part": {"state": {"status": "completed", "output": text}}})
            self.assertEqual(checks.summary(0)["status"], "observed" if backend == "omp" else "not_observed")

    def test_counts_alone_or_failed_comparisons_are_insufficient(self):
        checks = LocalVerification([1])
        for text in ("HitCellCount: 46\nEXIT:0", "Call 1 CUDA vs OMP matched IDs 46",
                     "Call 1 CUDA vs OMP matched IDs 46 max abs error=1",
                     "Call 1 CUDA vs OMP matched IDs 45 max abs error=0",
                     "Call 1 CUDA vs OMP matched IDs 46\nCall 2 CUDA vs OMP max abs error=0"):
            checks.observe({"type": "user", "message": {"content": [{"type": "tool_result", "content": text}]}})
            self.assertEqual(checks.summary(0)["status"], "not_observed")
