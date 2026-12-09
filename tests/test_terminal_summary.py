import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import _report_result, main, render_result
from agent_harness.runner import TaskInterrupted
from agent_harness.terminal_summary import SUMMARY_FILENAME


class TerminalSummaryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root / "results" / "run"
        self.run.mkdir(parents=True)
        self.metadata = self.run / "metadata.json"
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("Complete the task", encoding="utf-8")
        self.config = self.root / "experiments.json"
        self.config.write_text(json.dumps({
            "defaults": {"cwd": str(self.root), "results_dir": str(self.root / "results")},
            "agents": {"test": {"kind": "generic", "command": "unused-agent"}},
            "experiments": [{"name": "task", "agent": "test", "prompt_file": str(self.prompt)}],
        }), encoding="utf-8")
        tracking = patch("agent_harness.cli.ProcessRun")
        self.tracker = tracking.start().return_value
        self.addCleanup(tracking.stop)
        self.tracker.start.return_value = {
            "status": "completed", "coverage": "process_groups_and_inherited_environment",
        }
        self.tracker.preview.return_value = {"status": "preview", "coverage": "complete"}
        self.cleanup_line = ("Process cleanup: completed (SIGTERM=0, SIGKILL=0; "
                             "coverage=process_groups_and_inherited_environment)")

    def result(self, status="completed"):
        result = {
            "status": status, "exit_code": 0 if status == "completed" else 1,
            "duration_seconds": 1.25, "run_dir": str(self.run),
            "metrics": {"llm_calls": None, "known_totals": {"llm_calls": 345},
                        "notes": ["Input γ is recorded independently."]},
            "launch_command": "agent --api-key '<redacted>'", "launch_redacted": True,
            "environment_overrides": {"API_KEY": "<redacted>"},
        }
        self.metadata.write_text(json.dumps({**result, "retained_field": {"nested": True}}), encoding="utf-8")
        return result

    def run_result(self, result, *, interrupted=False, repeat=1):
        output, errors = io.StringIO(), io.StringIO()
        behavior = {"side_effect": TaskInterrupted(result)} if interrupted else {"return_value": result}
        with patch("agent_harness.cli.execute", **behavior), contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = main(["--config", str(self.config), "--repeat", str(repeat)])
        return code, output.getvalue(), errors.getvalue()

    def test_saved_report_matches_final_terminal_block_and_preserves_metadata(self):
        result = self.result()
        with patch("agent_harness.cli.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
            code, output, errors = self.run_result(result)
        saved = (self.run / SUMMARY_FILENAME).read_text(encoding="utf-8")
        self.assertEqual(code, 0)
        self.assertEqual(errors, "")
        self.assertEqual(output[output.index("task: completed "):], saved)
        self.assertTrue(output.startswith(self.cleanup_line + "\n"))
        self.assertIn(f"  {self.cleanup_line}\n", saved)
        self.assertEqual(saved.count("Process cleanup:"), 1)
        self.assertIn("LLM=≥345 (partial)", saved)
        self.assertIn("Input γ", saved)
        self.assertIn("Command (redacted): agent --api-key '<redacted>'", saved)
        self.assertIn(f"  Terminal summary: {self.run / SUMMARY_FILENAME}\n", saved)
        clock.now.assert_called_once()
        metadata = json.loads(self.metadata.read_text(encoding="utf-8"))
        self.assertEqual(metadata["terminal_summary_file"], str(self.run / SUMMARY_FILENAME))
        self.assertEqual(metadata["retained_field"], {"nested": True})
        self.assertEqual(metadata["status"], result["status"])
        self.assertEqual((self.run / SUMMARY_FILENAME).stat().st_mode & 0o777, 0o600)
        self.assertFalse(list(self.run.glob(".*.tmp")))

    def test_failure_timeout_and_interruption_also_save_reports(self):
        for status in ("nonzero_exit", "timeout", "launch_error", "validation_failed", "interrupted"):
            with self.subTest(status=status):
                result = self.result(status)
                if status == "validation_failed":
                    result["validation"] = {"status": "failed", "exit_code": 2}
                code, output, errors = self.run_result(result, interrupted=status == "interrupted")
                saved = (self.run / SUMMARY_FILENAME).read_text(encoding="utf-8")
                self.assertEqual(code, 130 if status == "interrupted" else 1)
                self.assertEqual(errors, "")
                self.assertEqual(output[output.index(f"task: {status} "):], saved)
                self.assertIn("Task status: FAILURE", saved)
                self.assertIn(f"  {self.cleanup_line}\n", saved)
                self.assertEqual(json.loads(self.metadata.read_text())["status"], status)

    def test_saved_report_uses_actual_signal_counts_and_coverage(self):
        self.tracker.start.return_value = {
            "status": "completed", "terminated_pids": [101, 102, 103], "killed_pids": [103],
            "coverage": "cgroup",
        }
        result = self.result()
        result["process_cleanup"] = {"status": "failed"}
        code, output, errors = self.run_result(result)
        saved = (self.run / SUMMARY_FILENAME).read_text(encoding="utf-8")
        line = "Process cleanup: completed (SIGTERM=3, SIGKILL=1; coverage=cgroup)"
        self.assertEqual(code, 0)
        self.assertEqual(errors, "")
        self.assertTrue(output.startswith(line + "\n"))
        self.assertIn(f"  {line}\n", saved)
        self.assertEqual(output[output.index("task: completed "):], saved)

    def test_skipped_cleanup_is_saved_as_skipped(self):
        self.tracker.start.return_value = {
            "status": "skipped", "coverage": "process_groups_and_descendants",
        }
        output = io.StringIO()
        with patch("agent_harness.cli.execute", return_value=self.result()), contextlib.redirect_stdout(output):
            code = main(["--config", str(self.config), "--skip-process-cleanup"])
        saved = (self.run / SUMMARY_FILENAME).read_text(encoding="utf-8")
        line = "Process cleanup: skipped (SIGTERM=0, SIGKILL=0; coverage=process_groups_and_descendants)"
        self.assertEqual(code, 0)
        self.assertTrue(output.getvalue().startswith(line + "\n"))
        self.assertIn(f"  {line}\n", saved)
        self.assertTrue(output.getvalue().endswith(saved))

    def test_interrupted_report_preserves_existing_cleanup_metadata(self):
        result = self.result("interrupted")
        result["startup_process_cleanup"] = {
            "status": "completed", "terminated_pids": [101], "coverage": "cgroup",
        }
        code, output, errors = self.run_result(result, interrupted=True)
        saved = (self.run / SUMMARY_FILENAME).read_text(encoding="utf-8")
        self.assertEqual(code, 130)
        self.assertEqual(errors, "")
        self.assertIn("  Process cleanup: completed (SIGTERM=1, SIGKILL=0; coverage=cgroup)\n", saved)
        self.assertEqual(output[output.index("task: interrupted "):], saved)

    def test_repeats_get_separate_reports(self):
        first = self.result()
        second_dir = self.root / "results" / "second"
        second_dir.mkdir()
        second = {**first, "run_dir": str(second_dir), "duration_seconds": 2.5}
        (second_dir / "metadata.json").write_text(json.dumps(second))
        output = io.StringIO()
        with patch("agent_harness.cli.execute", side_effect=[first, second]), contextlib.redirect_stdout(output):
            code = main(["--config", str(self.config), "--repeat", "2"])
        self.assertEqual(code, 0)
        for result in (first, second):
            path = Path(result["run_dir"]) / SUMMARY_FILENAME
            saved = path.read_text(encoding="utf-8")
            self.assertIn(saved, output.getvalue())
            self.assertIn(f"{result['duration_seconds']}s", saved)
            self.assertIn(f"  {self.cleanup_line}\n", saved)

    def test_failed_atomic_replacement_keeps_previous_file_and_original_failure(self):
        result = self.result("nonzero_exit")
        path = self.run / SUMMARY_FILENAME
        path.write_text("previous summary", encoding="utf-8")
        metadata_before = self.metadata.read_bytes()
        with patch("agent_harness.terminal_summary.os.replace", side_effect=PermissionError("read-only output")):
            code, output, errors = self.run_result(result)
        self.assertEqual(code, 1)
        self.assertIn("Task status: FAILURE (nonzero_exit)", output)
        self.assertIn("Unable to save terminal summary", errors)
        self.assertEqual(path.read_text(), "previous summary")
        self.assertEqual(self.metadata.read_bytes(), metadata_before)
        self.assertFalse(list(self.run.glob(".*.tmp")))

    def test_missing_run_directory_does_not_create_an_output_tree(self):
        result = self.result("launch_error")
        result["run_dir"] = str(self.root / "missing" / "run")
        code, output, errors = self.run_result(result)
        self.assertEqual(code, 1)
        self.assertIn("Task status: FAILURE (launch_error)", output)
        self.assertIn("Unable to save terminal summary", errors)
        self.assertFalse((self.root / "missing").exists())

    def test_metadata_failure_does_not_lose_saved_report_or_change_success(self):
        result = self.result()
        self.metadata.write_text("invalid JSON", encoding="utf-8")
        code, output, errors = self.run_result(result)
        self.assertEqual(code, 0)
        self.assertTrue(output.endswith((self.run / SUMMARY_FILENAME).read_text(encoding="utf-8")))
        self.assertIn("updating metadata failed", errors)
        self.assertEqual(self.metadata.read_text(), "invalid JSON")

    def test_report_survives_a_closed_terminal_pipe(self):
        result = self.result()
        with patch("agent_harness.cli.sys.stdout.write", side_effect=BrokenPipeError), self.assertRaises(BrokenPipeError):
            _report_result("task", result)
        self.assertTrue((self.run / SUMMARY_FILENAME).is_file())
        self.assertIn("terminal_summary_file", json.loads(self.metadata.read_text()))

    def test_renderer_is_read_only(self):
        result = self.result()
        before = set(self.root.rglob("*"))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rendered = render_result("task", result)
        self.assertIn("task: completed", rendered)
        self.assertNotIn("Process cleanup:", rendered)
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(set(self.root.rglob("*")), before)

    def test_real_dry_run_creates_no_report_or_metadata_fields(self):
        before = set(self.root.rglob("*"))
        output = io.StringIO()
        with patch("agent_harness.cli.save_summary") as save, contextlib.redirect_stdout(output):
            code = main(["--config", str(self.config), "--dry-run"])
        self.assertEqual(code, 0)
        self.assertNotIn("terminal_summary_file", json.loads(output.getvalue()))
        self.assertEqual(set(self.root.rglob("*")), before)
        save.assert_not_called()

    def test_interrupted_dry_run_does_not_save_a_report(self):
        result = self.result("interrupted")
        metadata_before = self.metadata.read_bytes()
        output = io.StringIO()
        with patch("agent_harness.cli.execute", side_effect=TaskInterrupted(result)), contextlib.redirect_stdout(output):
            code = main(["--config", str(self.config), "--dry-run"])
        self.assertEqual(code, 130)
        self.assertEqual(json.loads(output.getvalue())["status"], "interrupted")
        self.assertNotIn("terminal_summary_file", result)
        self.assertFalse((self.run / SUMMARY_FILENAME).exists())
        self.assertEqual(self.metadata.read_bytes(), metadata_before)


if __name__ == "__main__":
    unittest.main()
