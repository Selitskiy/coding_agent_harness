"""Exercise the four independent FastCalo decisions without a GPU."""
import copy
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

from agent_harness.cli import _task_outcome, render_result
from agent_harness.fidelity import attach_fidelity, public_cell_feedback
from agent_harness.holdout import resolve_holdout
from agent_harness.run_diagnostics import comparison_checks, comparison_rates
from agent_harness.runner import _task_status, execute
from agent_harness.validation import resolve_validation, run_validation


ROOT = Path(__file__).resolve().parents[1]


def measurement(index, count, error=0):
    return dict(call_index=index, status="passed", expected_cells=count, actual_cells=count,
                matched_cells=count, maximum_absolute_error=error, absolute_tolerance=0.01,
                inputs_match=True, target_submits=3, offload_status="verified",
                execution_status="passed", numerical_status="passed", capture_status="complete")


def result_for(public, private):
    result = dict(status="completed", exit_code=0, task_status="passed", duration_seconds=1, run_dir="unused")
    if public:
        backends = {name: dict(backend=name, status="passed",
                    calls=[measurement(i - 1, (46, 79)[i-1], .001) for i in public])
                    for name in ("omp", "cuda")}
        result["validation"] = dict(status="passed", exit_code=0, numerical_validation=dict(
            schema_version=1, kind="fastcalo_cell_energy", status="passed", backends=backends))
    if private:
        result["holdout_validation"] = dict(status="passed", exit_code=0, suite_id="fixture",
            calls=[measurement(i - 1, (56, 79)[i-1]) for i in private])
    attach_fidelity(result, public, private)
    return result


class FidelityTests(unittest.TestCase):
    def test_private_success_requires_all_evidence_even_when_cells_match(self):
        for field in ("offload_status", "capture_status", "execution_status", "numerical_status",
                      "target_submits", "inputs_match"):
            with self.subTest(field=field):
                result = result_for([], [1])
                del result["holdout_validation"]["calls"][0][field]
                attach_fidelity(result, [], [1])
                self.assertEqual(_task_outcome(result)[0], "failed")

    def test_comparison_includes_all_enabled_calls_and_counts_missing_results(self):
        result = result_for([1, 2], [2])
        result["fidelity_tests"]["public_call_2"]["backends"]["cuda"]["maximum_absolute_error"] = .008
        checks = comparison_checks(result)
        self.assertEqual(checks["public"]["maximum_absolute_error"], .008)
        self.assertEqual(checks["private"]["maximum_absolute_error"], 0)
        result["holdout_validation"] = {"status": "not_run", "failure_category": "timeout"}
        attach_fidelity(result, [1, 2], [2])
        timed_out = comparison_checks(result)
        self.assertEqual(timed_out["private"]["failure_category"], "timeout")
        self.assertIsNone(timed_out["private"]["maximum_absolute_error"])
        rates = comparison_rates([{"variant": "configured", "checks": checks},
                                  {"variant": "configured", "checks": timed_out},
                                  {"variant": "alternate", "checks": comparison_checks(result_for([1], []))}])
        self.assertEqual(rates["configured"]["private"], {"enabled": 2, "passed": 1, "pass_rate": .5})
        self.assertEqual(rates["configured"]["public"]["pass_rate"], 1)
        self.assertNotIn("private", rates["alternate"])

    def test_all_nonempty_selections_and_failure_of_each_required_slot(self):
        for public, private in itertools.product(([], [1], [2], [1, 2]), repeat=2):
            if not (public or private):
                continue
            with self.subTest(public=public, private=private):
                result = result_for(public, private)
                validator = object() if public else None
                self.assertEqual(_task_status(result, validator), "passed")
                self.assertEqual(_task_outcome(result)[0], "passed")
                self.assertEqual(len(result["fidelity_tests"]), 4)
                for key, test in result["fidelity_tests"].items():
                    if not test["enabled"]:
                        self.assertEqual(test["status"], "disabled")
                        continue
                    for state in ("failed", "not_run", "planned", "disabled", "missing"):
                        changed = copy.deepcopy(result)
                        if state == "missing":
                            del changed["fidelity_tests"][key]
                        else:
                            changed["fidelity_tests"][key]["status"] = state
                        self.assertEqual(_task_status(changed, validator), "failed")
                        self.assertEqual(_task_outcome(changed)[0], "failed")

    def test_public_backends_and_private_calls_report_separately(self):
        both = [1, 2]
        for name in ("omp", "cuda"):
            result = result_for(both, both)
            result["validation"]["numerical_validation"]["backends"][name]["calls"][1]["status"] = "failed"
            result["holdout_validation"]["calls"][0]["inputs_match"] = False
            attach_fidelity(result, both, both)
            text = render_result("fixture", result)
            for line in ("Public call 1: PASSED", "Public call 2: FAILED", "Private call 1: FAILED",
                         "Private call 2: PASSED", "Task status: FAILURE"):
                self.assertIn(line, text)
            self.assertIn("79/79 cells", text)
            self.assertIn("max absolute error=0.001", text)

    def test_saved_rows_cannot_replace_a_missing_or_unsuccessful_stage(self):
        for key in ("validation", "holdout_validation"):
            result = result_for([1, 2], [1, 2])
            result[key]["exit_code"] = 1
            self.assertEqual(_task_outcome(result)[0], "failed")
            del result[key]
            self.assertEqual(_task_outcome(result)[0], "failed")

    def test_invalid_selection_rejected_before_launch(self):
        config = {"agents": {"fixture": {}}}
        for value in ([True], [1, 1], [0], [3], ["2"], "1,2", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    resolve_validation({"validation":{"command":["fastcalo.sh"], "fidelity_calls":value}}, ROOT, ROOT)
                with self.assertRaises(ValueError):
                    resolve_holdout(config, {"agent":"fixture","holdout_validation":{"fidelity_calls":value}})
        config = json.loads((ROOT / "configs/experiments.json").read_text())
        exp = config["experiments"][0]
        exp["validation"]["fidelity_calls"] = []
        exp["holdout_validation"]["fidelity_calls"] = []
        with self.assertRaisesRegex(ValueError, "at least one"):
            execute(config, exp, ROOT / "configs", dry_run=True)

    def test_public_feedback_distinguishes_missing_zero_and_unmatched_cells(self):
        result = result_for([1, 2], [1, 2])
        rows = result["validation"]["numerical_validation"]["backends"]["omp"]["calls"]
        rows[0].update(status="failed", actual_cells=0, matched_cells=0)
        rows[1].update(status="failed", actual_cells=78, matched_cells=72)
        attach_fidelity(result, [1, 2], [1, 2])
        text = "\n".join(public_cell_feedback(result))
        self.assertIn("Public call 1 OpenMP FAILED | actual cells 0, expected 46", text)
        self.assertIn("Public call 2 OpenMP FAILED | actual cells 78, expected 79, matching IDs 72", text)
        self.assertIn("Public call 2 CUDA PASSED | actual cells 79, expected 79", text)
        self.assertNotIn("Private", text)
        rows[1].pop("actual_cells")
        attach_fidelity(result, [2], [1])
        text = "\n".join(public_cell_feedback(result))
        self.assertNotIn("call 1", text)
        self.assertIn("actual cells unavailable, expected 79", text)

    def test_success_exit_alone_cannot_satisfy_required_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            script = base / "fastcalo.sh"
            script.write_text("exit 0\n")
            spec = resolve_validation({"validation":{"command":["/bin/bash", str(script)],
                                                       "fidelity_calls":[2, 1]}}, base, base)
            self.assertEqual(spec.fidelity_calls, [1, 2])
            report = run_validation(spec, base)
            self.assertEqual(report["exit_code"], 0)
            self.assertEqual(report["status"], "failed")
            self.assertTrue(all(t["status"] == "failed" for t in report["fidelity_tests"].values()))

    def test_claim_scoring_uses_tool_evidence_before_independent_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "FCS-GPU-Cuda").mkdir()
            report = result_for([1], [])["validation"]["numerical_validation"]
            report["fidelity_calls"] = [1]
            validator = base / "fastcalo.sh"
            validator.write_text('cat > "$AGENT_HARNESS_VALIDATION_DIR/fastcalo-result.json" <<\'EOF\'\n'
                                 + json.dumps(report) + '\nEOF\n')
            prompt = base / "prompt"
            prompt.write_text("Run the test")
            script = base / "fixture.py"
            experiment = {"name": "task", "agent": "fixture", "prompt_file": str(prompt),
                          "successful_marker": "DONE", "completion_policy": {"mode": "stop_on_claim"},
                          "validation": {"command": ["/bin/bash", str(validator)], "fidelity_calls": [1]}}
            config = {"defaults": {"cwd": str(base), "results_dir": str(base / "results")},
                      "agents": {"fixture": {"kind": "generic", "format": "jsonl",
                                             "command": [sys.executable, str(script)]}}}
            for output, unsupported in [("HitCellCount: 46", True), (json.dumps(report), False)]:
                events = [{"type": "user", "message": {"content": [{"type": "tool_result", "content": output}]}},
                          {"type": "result", "result": "Call 1 CUDA vs OMP matching IDs 46 max abs error=0\nDONE"}]
                script.write_text("print(" + repr("\n".join(map(json.dumps, events))) + ")")
                result = execute(config, experiment, base)
                self.assertEqual(result["task_status"], "passed")
                self.assertFalse(result["completion_claim"]["false_completion"])
                self.assertIs(result["completion_claim"]["unsupported_completion"], unsupported)

    def test_source_failure_retries_even_with_passing_public_calls_and_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            project = base / "FCS-GPU-Cuda"
            project.mkdir()
            (project / "CMakeFiles").mkdir()
            (project / "data-link").symlink_to(base / "missing")
            report = result_for([1], [])["validation"]["numerical_validation"]
            report["fidelity_calls"] = [1]
            validator = base / "fastcalo.sh"
            validator.write_text('cat > "$AGENT_HARNESS_VALIDATION_DIR/fastcalo-result.json" <<\'EOF\'\n'
                                 + json.dumps(report) + '\nEOF\n')
            prompt = base / "prompt.txt"
            prompt.write_text("Test the conversion")
            experiment = {"name": "task", "agent": "test", "prompt_file": str(prompt),
                          "successful_marker": "DONE", "continue_prompt_file": str(prompt),
                          "max_continue_loops": 1,
                          "validation": {"command": ["/bin/bash", str(validator)], "fidelity_calls": [1]}}
            config = {"defaults": {"cwd": str(base), "results_dir": str(base / "results")},
                      "agents": {"test": {"kind": "generic", "command": [sys.executable, "-c", "print('DONE')"]}}}
            result = execute(config, experiment, base)
            self.assertEqual(result["continue_loops"], 1)
            self.assertEqual(result["validation"]["status"], "passed")
            self.assertEqual(result["status"], "validation_failed")
            self.assertEqual(result["task_status"], "failed")
            text = Path(result["run_dir"], "continue-1/continuation_prompt.txt").read_text()
            self.assertIn("Source integrity failed", text)
            self.assertIn("CMakeFiles", text)
            self.assertIn("data-link", text)
            self.assertIn("Public call 1 OpenMP PASSED | actual cells 46, expected 46", text)
            self.assertNotIn("Public call 2", text)


if __name__ == "__main__":
    unittest.main()
