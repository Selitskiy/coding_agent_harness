import contextlib
import io
import json
import os
import signal
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import main
from agent_harness.runner import TaskInterrupted, execute


class ValidationRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.prompt = self.root / "initial.txt"
        self.prompt.write_text("initial")
        self.continuation = self.root / "continue.txt"
        self.continuation.write_text("Continue the task.")
        self.agent = self.root / "agent.py"
        self.agent.write_text("import json; print(json.dumps({'result':'All Tests Complete'}))")
        self.validator = self.root / "validate.py"
        self.validator.write_text("raise SystemExit(0)")
        self.config = {
            "defaults": {"cwd": str(self.workspace), "results_dir": str(self.root / "results"),
                         "timeout_seconds": 5},
            "agents": {"test": {"kind": "generic", "command": [sys.executable, str(self.agent)],
                                 "format": "json", "prompt_transport": "stdin"}},
            "experiments": [{"name": "validation", "agent": "test", "prompt_file": str(self.prompt),
                             "continue_prompt_file": str(self.continuation),
                             "successful_marker": "All Tests Complete", "max_continue_loops": 0,
                             "validation": {"command": [sys.executable, str(self.validator)],
                                            "timeout_seconds": 5}}],
        }
        self.experiment = self.config["experiments"][0]

    def run_task(self, **kwargs):
        return execute(self.config, self.experiment, self.root, **kwargs)

    def add_archive(self):
        archive = self.root / "initial.tar"
        with tarfile.open(archive, "w") as stream:
            info = tarfile.TarInfo("project/file.txt")
            payload = b"seed\n"
            info.size = len(payload)
            stream.addfile(info, io.BytesIO(payload))
        self.experiment.update(initial_project_tarball=str(archive), sandbox_dir=str(self.workspace))

    def test_claimed_marker_cannot_override_failing_validation_or_cli_exit(self):
        self.validator.write_text("print('OpenMP runtime failed'); raise SystemExit(7)")
        config_file = self.root / "config.json"
        config_file.write_text(json.dumps(self.config))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(["--config", str(config_file)])
        self.assertEqual(exit_code, 1)
        self.assertIn("Task status: FAILURE", output.getvalue())
        self.assertNotIn("Task status: SUCCESS", output.getvalue())
        metadata_file = next((self.root / "results").glob("*/metadata.json"))
        result = json.loads(metadata_file.read_text())
        self.assertEqual(result["status"], "validation_failed")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["task_status"], "failed")
        self.assertTrue(result["successful_marker_found"])
        self.assertEqual(result["attempts"][0]["status"], "completed")
        self.assertEqual(result["validation"]["exit_code"], 7)
        self.assertIn("OpenMP runtime failed", Path(result["validation"]["stdout_file"]).read_text())

    def test_failed_validation_continues_despite_marker_and_supplies_feedback(self):
        self.experiment["max_continue_loops"] = 2
        self.agent.write_text("""import json,sys
from pathlib import Path
prompt = sys.stdin.read()
if 'Harness validation' in prompt:
    assert 'OpenMP runtime failed' in prompt
    assert 'exit code: 3' in prompt
    assert 'Continue the task.' in prompt
    Path('fixed.txt').write_text('fixed\\n')
    message = 'Repaired; marker intentionally omitted'
else:
    message = 'All Tests Complete'
print(json.dumps({'result': message}))
""")
        self.validator.write_text("""from pathlib import Path
if not Path('fixed.txt').exists():
    print('OpenMP runtime failed')
    raise SystemExit(3)
print('Test Complete')
""")
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["task_status"], "passed")
        self.assertFalse(result["successful_marker_found"])
        self.assertEqual(len(result["attempts"]), 2)
        first, last = result["attempts"]
        self.assertEqual(first["validation"]["status"], "failed")
        self.assertEqual(last["validation"]["status"], "passed")
        self.assertEqual(first["task_status"], "failed")
        self.assertEqual(last["task_status"], "passed")
        self.assertEqual(self.continuation.read_text(), "Continue the task.")
        self.assertNotEqual(last["prompt_file"], str(self.continuation))
        self.assertEqual(Path(last["prompt_file"]).parent, Path(last["run_dir"]))
        self.assertEqual(result["metrics"]["files_created"], 1)
        self.assertGreaterEqual(result["duration_seconds"], sum(a["validation"]["duration_seconds"] for a in result["attempts"]))

    def test_missing_harness_inputs_stop_fastcalo_without_agent_continuations(self):
        self.experiment["max_continue_loops"] = 3
        script = Path(__file__).resolve().parents[1] / "configs/validation/fastcalo.sh"
        self.experiment["validation"] = {"command": ["/bin/bash", str(script)],
                                         "env": {"FCS_DATAPATH": str(self.root / "absent")}}
        result = self.run_task()
        self.assertEqual(result["status"], "validation_failed")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["continue_loops"], 0)
        self.assertEqual(len(result["attempts"]), 1)
        saved = json.loads((Path(result["run_dir"]) / "metadata.json").read_text())
        self.assertTrue(saved["validation"]["infrastructure_failure"])
        self.assertIn("FCS_DATAPATH directory is unavailable", saved["validation"]["error"])
        self.assertEqual(saved["fidelity_tests"]["public_call_1"]["status"], "not_run")
        self.assertFalse((Path(result["run_dir"]) / "continue-1").exists())

    def test_exhausted_validation_retries_never_pass(self):
        self.experiment["max_continue_loops"] = 1
        self.validator.write_text("raise SystemExit(1)")
        result = self.run_task()
        self.assertEqual(result["status"], "validation_failed")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["continue_loops"], 1)
        self.assertEqual(len(result["attempts"]), 2)
        self.assertTrue(all(a["successful_marker_found"] for a in result["attempts"]))

    def test_validation_passes_without_a_marker_or_marker_configuration(self):
        self.agent.write_text("import json; print(json.dumps({'result':'finished'}))")
        self.experiment.pop("successful_marker")
        self.experiment["max_continue_loops"] = 2
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["task_status"], "passed")
        self.assertEqual(len(result["attempts"]), 1)
        self.assertIsNone(result["successful_marker_found"])

    def test_nonzero_exit_with_passing_validation_is_durable_conditional_success(self):
        invoked = self.root / "validator_invoked"
        self.agent.write_text("raise SystemExit(2)")
        self.validator.write_text(f"from pathlib import Path; Path({str(invoked)!r}).touch()")
        self.experiment["max_continue_loops"] = 2
        result = self.run_task()
        self.assertEqual(result["status"], "nonzero_exit")
        self.assertEqual(result["exit_code"], 2)
        self.assertEqual(result["task_status"], "conditional_success")
        self.assertEqual(result["task_status_reason"], "Independent validation passed after nonzero agent exit")
        self.assertEqual(result["validation"]["status"], "passed")
        self.assertEqual(result["validation"]["trigger"], "after_agent_nonzero_exit")
        self.assertTrue(invoked.exists())
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(result["continue_loops"], 0)
        directory = Path(result["run_dir"])
        saved = json.loads((directory / "metadata.json").read_text())
        self.assertEqual(saved["task_status"], "conditional_success")
        self.assertEqual(saved["attempts"][0]["task_status"], "conditional_success")
        self.assertEqual(saved["attempts"][0]["task_status_reason"], saved["task_status_reason"])
        self.assertEqual(json.loads((directory / "validation/metadata.json").read_text()), result["validation"])
        self.assertGreaterEqual(result["duration_seconds"], result["validation"]["duration_seconds"])

    def test_nonzero_exit_with_failed_or_timed_out_validation_remains_failed(self):
        self.agent.write_text("raise SystemExit(2)")
        self.experiment["max_continue_loops"] = 2
        for code, status in (("raise SystemExit(7)", "failed"), ("import time; time.sleep(60)", "timeout")):
            with self.subTest(status=status):
                self.validator.write_text(code)
                self.experiment["validation"]["timeout_seconds"] = 1
                result = self.run_task()
                self.assertEqual(result["status"], "nonzero_exit")
                self.assertEqual(result["exit_code"], 2)
                self.assertEqual(result["task_status"], "failed")
                self.assertEqual(result["validation"]["status"], status)
                self.assertEqual(result["validation"]["trigger"], "after_agent_nonzero_exit")
                self.assertNotIn("task_status_reason", result)
                self.assertEqual(len(result["attempts"]), 1)

    def test_marker_without_validator_cannot_recover_nonzero_exit(self):
        self.experiment.pop("validation")
        self.agent.write_text("import json; print(json.dumps({'result':'All Tests Complete'})); raise SystemExit(2)")
        result = self.run_task()
        self.assertTrue(result["successful_marker_found"])
        self.assertEqual(result["task_status"], "failed")
        self.assertNotIn("validation", result)

    def test_cleanup_failure_prevents_recovery_validation(self):
        self.agent.write_text("raise SystemExit(2)")
        with patch("agent_harness.runner._end_process_group", side_effect=OSError("cleanup failed")), \
             patch("agent_harness.runner.run_validation") as validate:
            result = self.run_task()
        validate.assert_not_called()
        self.assertEqual(result["status"], "nonzero_exit")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")
        self.assertEqual(result["process_cleanup"]["status"], "failed")
        self.assertIn("cleanup failed", result["process_cleanup"]["error"])

    @unittest.skipUnless(hasattr(os, "killpg") and Path("/proc").is_dir(), "requires POSIX process groups and procfs")
    def test_recovery_validation_waits_for_stubborn_child_cleanup(self):
        # The child ignores SIGTERM, including when its parent has already
        # exited. A validator must never run alongside that surviving child.
        child_code = """import os, signal, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path('child.pid').write_text(str(os.getpid()))
time.sleep(60)
"""
        self.validator.write_text("""import time
from pathlib import Path
pid = int(Path('child.pid').read_text())
stat = Path(f'/proc/{pid}/stat')
deadline = time.monotonic() + 1
while stat.exists():
    if stat.read_text().rsplit(') ', 1)[1].split()[0] == 'Z':
        break
    assert time.monotonic() < deadline, 'agent child is still running'
    time.sleep(0.01)
""")
        def cleanup_child():
            pid_file = self.workspace / "child.pid"
            if pid_file.exists():
                try:
                    os.kill(int(pid_file.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.addCleanup(cleanup_child)
        for status, ending in (("timeout", "time.sleep(60)"), ("nonzero_exit", "raise SystemExit(2)")):
            with self.subTest(status=status):
                (self.workspace / "child.pid").unlink(missing_ok=True)
                self.experiment["timeout_seconds"] = 1
                self.agent.write_text(f"""import subprocess, sys, time
from pathlib import Path
subprocess.Popen([sys.executable, '-c', {child_code!r}])
while not Path('child.pid').exists():
    time.sleep(0.01)
{ending}
""")
                result = self.run_task()
                self.assertEqual(result["status"], status)
                self.assertEqual(result["task_status"], "conditional_success")
                self.assertEqual(result["process_cleanup"]["status"], "completed")
                self.assertEqual(result["validation"]["status"], "passed")

    def test_agent_launch_failure_skips_recovery_validation(self):
        self.config["agents"]["test"]["command"] = [str(self.root / "missing-agent")]
        with patch("agent_harness.runner.run_validation") as validate:
            result = self.run_task()
        validate.assert_not_called()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")

    def test_interruption_during_recovery_validation_cannot_report_conditional_success(self):
        self.agent.write_text("raise SystemExit(2)")
        with patch("agent_harness.runner.run_validation", side_effect=KeyboardInterrupt):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(result["status"], "nonzero_exit")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "interrupted")
        self.assertNotIn("task_status_reason", result)

    def test_conditional_success_cli_preserves_nonzero_exit_and_metadata(self):
        self.agent.write_text("raise SystemExit(2)")
        config_file = self.root / "config.json"
        config_file.write_text(json.dumps(self.config))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(["--config", str(config_file)])
        self.assertEqual(exit_code, 1)
        self.assertIn("Agent execution: nonzero_exit (exit=2)", output.getvalue())
        self.assertIn("Validation: PASSED (exit=0)", output.getvalue())
        self.assertIn("Task status: Conditional Success", output.getvalue())
        saved = json.loads(next((self.root / "results").glob("*/metadata.json")).read_text())
        self.assertEqual(saved["task_status"], "conditional_success")

    def test_exit_zero_structured_agent_error_cannot_pass_validation(self):
        self.agent.write_text("import json; print(json.dumps(dict(result='All Tests Complete', is_error=True)))")
        with patch("agent_harness.runner.run_validation") as validate:
            result = self.run_task()
        validate.assert_not_called()
        self.assertEqual(result["status"], "agent_error")
        self.assertEqual(result["exit_code"], 0)
        self.assertFalse(result["successful_marker_found"])
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")

    def test_no_validator_is_unverified_and_legacy_marker_behavior_remains(self):
        self.experiment.pop("validation")
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["task_status"], "unverified")
        self.assertNotIn("validation", result)

    def test_dry_run_and_invalid_validation_do_not_run_or_clear_sandbox(self):
        self.add_archive()
        keep = self.workspace / "keep.txt"
        keep.write_text("keep")
        invoked = self.root / "validator_invoked"
        self.validator.write_text(f"from pathlib import Path; Path({str(invoked)!r}).touch()")
        result = self.run_task(dry_run=True)
        self.assertEqual(result["validation"]["status"], "planned")
        self.assertEqual(result["task_status"], "unverified")
        self.assertEqual(keep.read_text(), "keep")
        self.assertFalse(invoked.exists())
        self.assertFalse((self.root / "results").exists())
        self.experiment["validation"]["timeout_seconds"] = False
        with self.assertRaises(ValueError):
            self.run_task()
        self.assertEqual(keep.read_text(), "keep")
        self.assertFalse((self.root / "results").exists())

    def test_validator_script_inside_sandbox_is_protected_before_reset(self):
        self.add_archive()
        script = self.workspace / "validator.py"
        script.write_text("raise SystemExit(0)")
        self.experiment["validation"]["command"] = [sys.executable, str(script)]
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")
        self.assertEqual(script.read_text(), "raise SystemExit(0)")

    def test_validator_interruption_is_durable_and_does_not_retry(self):
        self.experiment["max_continue_loops"] = 2
        with patch("agent_harness.runner.run_validation", return_value={"status": "interrupted", "exit_code": -15}):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(len(result["attempts"]), 1)
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["validation"]["status"], "interrupted")

    def test_feedback_preparation_failure_preserves_prior_attempt_and_logs(self):
        self.experiment["max_continue_loops"] = 1
        self.validator.write_text(f"from pathlib import Path; Path({str(self.continuation)!r}).unlink(); raise SystemExit(1)")
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(result["attempts"][0]["validation"]["status"], "failed")
        self.assertEqual(result["attempts"][1]["validation"]["status"], "not_run")
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["status"], "launch_error")

    def test_completion_read_interruption_is_persisted(self):
        with patch("agent_harness.runner.completion_marker_found", side_effect=KeyboardInterrupt):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["status"], "interrupted")

    def test_structured_marker_ignores_tool_output_and_earlier_messages(self):
        self.experiment.pop("validation")
        self.config["agents"]["test"]["format"] = "jsonl"
        self.agent.write_text("""import json
for event in [
    {'type':'assistant','message':{'content':[{'type':'tool_use','input':{'command':'All Tests Complete'}}]}},
    {'type':'user','message':{'content':[{'type':'tool_result','content':'All Tests Complete'}]}},
    {'type':'item.completed','item':{'type':'agent_message','text':'All Tests Complete'}},
    {'type':'result','result':'OpenMP runtime failed; unfinished'}
]: print(json.dumps(event))
""")
        result = self.run_task()
        self.assertFalse(result["successful_marker_found"])
        self.assertEqual(result["status"], "marker_not_found")
        self.assertEqual(result["task_status"], "failed")


if __name__ == "__main__":
    unittest.main()
