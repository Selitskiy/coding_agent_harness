import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import main
from agent_harness.runner import TaskInterrupted


class CliTaskStatusTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        prompt = self.root / "prompt.txt"
        prompt.write_text("Complete the task", encoding="utf-8")
        self.config = self.root / "experiments.json"
        self.config.write_text(json.dumps({
            "defaults": {"cwd": str(self.root), "results_dir": str(self.root / "results")},
            "agents": {"test": {"kind": "generic", "command": "unused-agent"}},
            "experiments": [{"name": "task", "agent": "test", "prompt_file": str(prompt)}],
        }), encoding="utf-8")

    def result(self, status="completed", **extra):
        result = {"status": status, "exit_code": 0 if status == "completed" else 1,
                "duration_seconds": 1.25, "run_dir": str(self.root / "results" / "run"),
                "metrics": {}, **extra}
        run_dir = Path(result["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metadata.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    def run_result(self, result, *, interrupted=False):
        output = io.StringIO()
        arguments = {"side_effect": TaskInterrupted(result)} if interrupted else {"return_value": result}
        with patch("agent_harness.cli.execute", **arguments), contextlib.redirect_stdout(output):
            exit_code = main(["--config", str(self.config)])
        return exit_code, output.getvalue()

    def test_independently_validated_task_reports_success_and_marker_separately(self):
        result = self.result(task_status="passed", validation={"status": "passed", "exit_code": 0},
                             successful_marker="All Tests Complete", successful_marker_found=True)
        exit_code, output = self.run_result(result)
        self.assertEqual(exit_code, 0)
        self.assertIn("  Agent execution: completed (exit=0)", output)
        self.assertIn("  Completion marker: FOUND (agent-reported)", output)
        self.assertIn("  Validation: PASSED (exit=0)", output)
        self.assertIn("  Task status: SUCCESS (independent validation passed)", output)
        self.assertEqual(output.count("  Task status:"), 1)

    def test_passing_validator_is_authoritative_with_missing_or_unconfigured_marker(self):
        for marker in (None, "All Tests Complete"):
            with self.subTest(marker=marker):
                result = self.result(task_status="passed", validation={"status": "passed", "exit_code": 0},
                                     successful_marker=marker, successful_marker_found=False)
                exit_code, output = self.run_result(result)
                self.assertEqual(exit_code, 0)
                label = "MISSING" if marker else "NOT CONFIGURED"
                self.assertIn(f"  Completion marker: {label} (agent-reported)", output)
                self.assertIn("  Task status: SUCCESS (independent validation passed)", output)

    def test_conditional_success_preserves_failure_details_and_cli_exit(self):
        for status, agent_exit in (("timeout", 143), ("nonzero_exit", 2)):
            for marker_found in (False, True):
                with self.subTest(status=status, marker_found=marker_found):
                    validation = {"status": "passed", "exit_code": 0, "trigger": f"after_agent_{status}"}
                    attempt = self.result(status, exit_code=agent_exit, task_status="conditional_success",
                                          validation=validation, process_cleanup={"status": "completed"})
                    result = {**attempt, "attempts": [attempt], "successful_marker": "All Tests Complete",
                              "successful_marker_found": marker_found}
                    exit_code, output = self.run_result(result)
                    self.assertEqual(exit_code, 1)
                    self.assertIn(f"Agent execution: {status} (exit={agent_exit})", output)
                    self.assertIn("Validation: PASSED (exit=0)", output)
                    self.assertIn(f"Validation trigger: after_agent_{status}", output)
                    self.assertIn("Task status: Conditional Success (Independent validation passed after", output)
                    self.assertEqual(output.count("  Task status:"), 1)

    def test_conditional_success_requires_fresh_passing_validation_and_cleanup(self):
        valid = {"status": "passed", "exit_code": 0, "trigger": "after_agent_timeout"}
        invalid_cases = [
            {"validation": None},
            {"validation": {"status": "not_run", "exit_code": None}},
            {"validation": {**valid, "status": "failed"}},
            {"validation": {**valid, "exit_code": 1}},
            {"validation": {**valid, "exit_code": None}},
            {"validation": {"status": "passed", "exit_code": 0}},
            {"validation": {**valid, "trigger": "after_agent_nonzero_exit"}},
            {"process_cleanup": {"status": "failed"}},
            {"status": "interrupted"},
            {"status": "launch_error"},
            {"status": "completed"},
            {"attempts": [self.result()]},
        ]
        for extra in invalid_cases:
            with self.subTest(extra=extra):
                result = self.result("timeout", exit_code=143, task_status="conditional_success",
                                     validation=valid, process_cleanup={"status": "completed"})
                result.update(extra)
                exit_code, output = self.run_result(result)
                self.assertEqual(exit_code, 1)
                self.assertIn("Task status: FAILURE", output)
                self.assertNotIn("Task status: Conditional Success", output)

    def test_completed_execution_without_validator_remains_unverified(self):
        for marker in (None, "All Tests Complete"):
            with self.subTest(marker=marker):
                # Missing task_status covers older callers and mocked results.
                result = self.result(successful_marker=marker, successful_marker_found=bool(marker))
                exit_code, output = self.run_result(result)
                self.assertEqual(exit_code, 0)
                self.assertIn("  Validation: NOT CONFIGURED", output)
                self.assertIn("  Task status: UNVERIFIED (no independent validation configured)", output)
                self.assertNotIn("Task status: SUCCESS", output)

    def test_unknown_totals_display_recorded_subtotals(self):
        result = self.result(metrics={"llm_calls": None, "tool_calls": 734, "subagents": None,
                                      "known_totals": {"llm_calls": 345, "subagents": 0}})
        _, output = self.run_result(result)
        self.assertIn("Calls: LLM=≥345 (partial), tools=734, subagents=≥0 (partial)", output)
        self.assertIsNone(result["metrics"]["llm_calls"])

    def test_marker_found_cannot_override_failed_independent_validation(self):
        validation = {"status": "failed", "exit_code": 1,
                      "stdout_file": "/logs/validation.stdout.txt", "stderr_file": "/logs/validation.stderr.txt"}
        attempt = self.result(validation=validation, successful_marker_found=True)
        result = self.result("validation_failed", exit_code=0, task_status="failed", validation=validation,
                             attempts=[attempt], successful_marker="All Tests Complete", successful_marker_found=True)

        exit_code, output = self.run_result(result)

        self.assertEqual(exit_code, 1)
        self.assertIn("  Agent execution: completed (exit=0)", output)
        self.assertIn("  Completion marker: FOUND (agent-reported)", output)
        self.assertIn("  Validation: FAILED (exit=1)", output)
        self.assertIn("  Validation stdout: /logs/validation.stdout.txt", output)
        self.assertIn("  Validation stderr: /logs/validation.stderr.txt", output)
        self.assertIn("  Task status: FAILURE (validation_failed)", output)
        self.assertNotIn("Task status: SUCCESS", output)

    def test_validation_nonpass_fails_even_if_aggregate_fields_claim_success(self):
        for status, label in (("failed", "FAILED"), ("timeout", "TIMEOUT"),
                              ("launch_error", "FAILED (launch_error)"), ("not_run", "NOT RUN")):
            with self.subTest(status=status):
                result = self.result(task_status="passed", validation={"status": status, "exit_code": None},
                                     successful_marker="All Tests Complete", successful_marker_found=True)
                exit_code, output = self.run_result(result)
                self.assertEqual(exit_code, 1)
                self.assertIn(f"  Validation: {label}", output)
                self.assertIn("  Task status: FAILURE", output)
                self.assertNotIn("Task status: SUCCESS", output)

    def test_failed_task_status_overrides_passing_validator(self):
        result = self.result(task_status="failed", validation={"status": "passed", "exit_code": 0})
        exit_code, output = self.run_result(result)
        self.assertEqual(exit_code, 1)
        self.assertIn("  Task status: FAILURE (task failed)", output)

    def test_nonzero_agent_or_validator_exit_prevents_claimed_task_pass(self):
        for agent_exit, validation_exit in ((1, 0), (0, 1)):
            with self.subTest(agent_exit=agent_exit, validation_exit=validation_exit):
                result = self.result(exit_code=agent_exit, task_status="passed",
                                     validation={"status": "passed", "exit_code": validation_exit})
                exit_code, output = self.run_result(result)
                self.assertEqual(exit_code, 1)
                self.assertIn("  Task status: FAILURE", output)
                self.assertNotIn("Task status: SUCCESS", output)

    def test_claimed_task_pass_without_validation_is_unverified(self):
        result = self.result(task_status="passed")
        exit_code, output = self.run_result(result)
        self.assertEqual(exit_code, 0)
        self.assertIn("  Task status: UNVERIFIED", output)
        self.assertNotIn("Task status: SUCCESS", output)

    def test_failed_status_takes_precedence_over_exit_code_and_marker(self):
        for status in ("timeout", "nonzero_exit", "launch_error", "marker_not_found"):
            with self.subTest(status=status):
                # A zero process exit or marker in the output cannot override
                # the runner's final outcome (for example, marker_not_found).
                result = self.result(status, exit_code=0, task_status="passed",
                                     validation={"status": "passed", "exit_code": 0},
                                     successful_marker="All Tests Complete",
                                     successful_marker_found=status != "marker_not_found")
                exit_code, output = self.run_result(result)
                self.assertEqual(exit_code, 1)
                self.assertIn(f"  Task status: FAILURE ({status})", output)
                self.assertNotIn("Task status: SUCCESS", output)
                timestamps = [line.removeprefix("  Report timestamp: ") for line in output.splitlines()
                              if line.startswith("  Report timestamp: ")]
                self.assertEqual(len(timestamps), 1)
                self.assertIsNotNone(datetime.fromisoformat(timestamps[0]).utcoffset())

    def test_interrupted_task_reports_failure_and_preserves_interrupt_exit_code(self):
        result = self.result("interrupted", exit_code=0, task_status="passed", successful_marker_found=True,
                             validation={"status": "passed", "exit_code": 0}, attempts=[self.result()])
        exit_code, output = self.run_result(result, interrupted=True)
        self.assertEqual(exit_code, 130)
        self.assertIn("  Agent execution: completed (exit=0)", output)
        self.assertIn("  Task status: FAILURE (interrupted)", output)
        self.assertNotIn("Task status: SUCCESS", output)

    def test_timeout_cleanup_failure_stops_repetitions_after_saving_report(self):
        result = self.result("timeout", timeout_seconds=5, timeout_scope="run",
                             timeout_reason="Total clean run time budget exhausted",
                             max_continue_loops=3, continue_loops=1, process_cleanup={"status": "failed"})
        errors = io.StringIO()
        with patch("agent_harness.cli.execute", return_value=result) as run, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
            self.assertEqual(main(["--config", str(self.config), "--repeat", "2"]), 2)
        run.assert_called_once()
        self.assertIn("Timed-out process cleanup failed", errors.getvalue())
        self.assertTrue(Path(result["run_dir"], "terminal_summary.txt").exists())

    def test_dry_run_remains_json_without_task_status_line(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(["--config", str(self.config), "--dry-run"])
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output.getvalue())["agent_key"], "test")
        self.assertNotIn("Task status:", output.getvalue())
        self.assertNotIn("Agent execution:", output.getvalue())
        self.assertNotIn("Completion marker:", output.getvalue())
        self.assertNotIn("Validation:", output.getvalue())
        self.assertNotIn("Report timestamp:", output.getvalue())

    def test_unexpected_task_error_reports_failure_on_stderr(self):
        output = io.StringIO()
        errors = io.StringIO()
        with patch("agent_harness.cli.execute", side_effect=RuntimeError("task setup failed")), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            exit_code = main(["--config", str(self.config)])
        self.assertEqual(exit_code, 1)
        self.assertIn("task: ERROR: task setup failed", errors.getvalue())
        self.assertIn("  Task status: FAILURE (error)", errors.getvalue())
        timestamps = [line.removeprefix("  Report timestamp: ") for line in errors.getvalue().splitlines()
                      if line.startswith("  Report timestamp: ")]
        self.assertEqual(len(timestamps), 1)
        self.assertIsNotNone(datetime.fromisoformat(timestamps[0]).utcoffset())


if __name__ == "__main__":
    unittest.main()
