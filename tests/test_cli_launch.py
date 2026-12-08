import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import main
from agent_harness.runner import TaskInterrupted


class CliLaunchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("Private task text", encoding="utf-8")
        self.config = self.root / "experiments.json"
        self.config.write_text(json.dumps({
            "defaults": {"cwd": str(self.root), "results_dir": str(self.root / "results")},
            "agents": {"test": {
                "kind": "generic", "command": [sys.executable, "-c", "print('agent output')"],
                "prompt_transport": "stdin", "env": {"API_KEY": "private-key-value"},
            }},
            "experiments": [{"name": "task", "agent": "test", "prompt_file": str(self.prompt)}],
        }), encoding="utf-8")

    def result(self, status="completed", **extra):
        result = {"status": status, "exit_code": 0 if status == "completed" else None,
                "duration_seconds": 1.25, "run_dir": str(self.root / "results" / "run"),
                "metrics": {}, **extra}
        run_dir = Path(result["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metadata.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    def launch(self, command="cd /actual/work && actual-agent --session generated-id", **extra):
        return {"cwd": "/actual/work", "launch_command": command,
                "environment_overrides": {"Z_NOTE": "first line\nsecond line", "A_SETTING": "actual value"},
                "environment_unset": ["Z_REMOVED", "A_REMOVED"], "launch_redacted": False, **extra}

    def run_result(self, result, *, interrupted=False):
        output = io.StringIO()

        def execute(*args, **kwargs):
            # A preflight configuration cannot describe a generated session or
            # the final adapter environment. Launch details belong to the result.
            self.assertIn("task: starting", output.getvalue())
            self.assertNotIn("  Launch", output.getvalue())
            self.assertNotIn("    Command", output.getvalue())
            if interrupted:
                raise TaskInterrupted(result)
            return result

        with patch("agent_harness.cli.execute", side_effect=execute), contextlib.redirect_stdout(output):
            exit_code = main(["--config", str(self.config)])
        return exit_code, output.getvalue()

    def test_final_output_prints_captured_launch_with_sorted_environment(self):
        launch = self.launch()
        exit_code, output = self.run_result(self.result(**launch))

        self.assertEqual(exit_code, 0)
        self.assertEqual(output.count("  Launch:"), 1)
        self.assertIn("    Working directory: /actual/work", output)
        self.assertIn('    Environment overrides: {"A_SETTING": "actual value", '
                      '"Z_NOTE": "first line\\nsecond line"}', output)
        self.assertIn('    Environment unset: ["A_REMOVED", "Z_REMOVED"]', output)
        self.assertEqual(output.count("    Command: " + launch["launch_command"]), 1)

    def test_each_continuation_launch_is_printed_once(self):
        first = self.launch("cd /actual/work && agent --session initial < initial.txt")
        last = self.launch("cd /actual/work && agent --session continuation < continue.txt",
                           environment_overrides={"ATTEMPT": "continuation"})
        result = self.result(**last, attempts=[first, last])

        exit_code, output = self.run_result(result)

        self.assertEqual(exit_code, 0)
        self.assertIn("  Launch (attempt 1):", output)
        self.assertIn("  Launch (attempt 2):", output)
        self.assertEqual(output.count(first["launch_command"]), 1)
        self.assertEqual(output.count(last["launch_command"]), 1)
        self.assertLess(output.index(first["launch_command"]), output.index(last["launch_command"]))

    def test_single_attempt_list_does_not_duplicate_aggregate_launch(self):
        launch = self.launch()
        exit_code, output = self.run_result(self.result(**launch, attempts=[launch]))

        self.assertEqual(exit_code, 0)
        self.assertEqual(output.count(launch["launch_command"]), 1)
        self.assertEqual(output.count("  Launch:"), 1)

    def test_redacted_launch_is_labeled_and_does_not_expose_configured_secret(self):
        launch = self.launch("cd /actual/work && env 'API_KEY=<redacted>' actual-agent",
                             environment_overrides={"API_KEY": "<redacted>"}, launch_redacted=True)

        exit_code, output = self.run_result(self.result(**launch))

        self.assertEqual(exit_code, 0)
        self.assertIn("    Command (redacted): " + launch["launch_command"], output)
        self.assertIn('    Environment overrides: {"API_KEY": "<redacted>"}', output)
        self.assertNotIn("private-key-value", output)

    def test_failure_and_interruption_still_report_captured_launch(self):
        for status in ("nonzero_exit", "timeout", "launch_error", "interrupted"):
            with self.subTest(status=status):
                launch = self.launch()
                exit_code, output = self.run_result(self.result(status, **launch),
                                                    interrupted=status == "interrupted")

                self.assertEqual(exit_code, 130 if status == "interrupted" else 1)
                self.assertEqual(output.count(launch["launch_command"]), 1)
                self.assertIn(f"task: {status}", output)
                self.assertEqual(output.count("  Report timestamp: "), 1)

    def test_preparation_failure_reports_unavailable_command(self):
        exit_code, output = self.run_result(self.result("launch_error"))

        self.assertEqual(exit_code, 1)
        self.assertIn("    Command: unavailable (launch preparation did not finish)", output)
        self.assertIn("    Working directory: unavailable", output)
        self.assertNotIn("agent output", output)

    def test_real_run_masks_credential_arguments_in_startup_and_final_output(self):
        credential = "private-startup-credential"
        config = json.loads(self.config.read_text(encoding="utf-8"))
        config["agents"]["test"]["args"] = ["--api-key", credential]
        self.config.write_text(json.dumps(config), encoding="utf-8")
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            exit_code = main(["--config", str(self.config)])

        self.assertEqual(exit_code, 0)
        self.assertEqual(output.getvalue().count('"args": ["--api-key", "<redacted>"]'), 2)
        self.assertNotIn(credential, output.getvalue())
        self.assertNotIn("private-key-value", output.getvalue())
        metadata_path = next((self.root / "results").glob("*/metadata.json"))
        metadata = metadata_path.read_text(encoding="utf-8")
        self.assertNotIn(credential, metadata)
        self.assertNotIn("private-key-value", metadata)
        summary_path = metadata_path.parent / "terminal_summary.txt"
        summary = summary_path.read_text(encoding="utf-8")
        self.assertTrue(output.getvalue().endswith(summary))
        self.assertNotIn(credential, summary)
        self.assertNotIn("private-key-value", summary)
        self.assertEqual(json.loads(metadata)["terminal_summary_file"], str(summary_path))

    def test_real_dry_run_stays_read_only_json_with_launch_metadata(self):
        output = io.StringIO()
        before = set(self.root.rglob("*"))

        with contextlib.redirect_stdout(output):
            exit_code = main(["--config", str(self.config), "--dry-run"])

        self.assertEqual(exit_code, 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["cwd"], str(self.root))
        self.assertTrue(result["launch_command"])
        self.assertEqual(result["environment_overrides"]["API_KEY"], "<redacted>")
        self.assertTrue(result["launch_redacted"])
        self.assertIsInstance(result["environment_unset"], list)
        self.assertNotIn("task: starting", output.getvalue())
        self.assertNotIn("  Launch:", output.getvalue())
        self.assertNotIn("private-key-value", output.getvalue())
        self.assertNotIn(self.prompt.read_text(), output.getvalue())
        self.assertEqual(set(self.root.rglob("*")), before)


if __name__ == "__main__":
    unittest.main()
