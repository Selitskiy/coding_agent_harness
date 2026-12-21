import json
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.opencode_wait import (
    BACKGROUND_WAIT_TIMEOUT_KEY, OpenCodeBackgroundWaitTimeout, wait_for_opencode,
)
from agent_harness.runner import execute


def event(typ, session="root", **fields):
    return json.dumps(dict(type=typ, sessionID=session, **fields)).encode() + b"\n"


JOBS = [{"id": "sh_search", "kind": "shell", "title": "find / -name omp.h"}]


class SimulatedProcess:
    """Append scheduled output as the wait loop advances its clock."""
    args = ["opencode", "run"]

    def __init__(self, path, schedule):
        self.path = path
        self.path.write_bytes(event("step_start"))
        self.schedule = list(schedule)
        self.now = 0.0
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        end = self.now + timeout
        while self.schedule and self.schedule[0][0] <= end:
            self.now, payload = self.schedule.pop(0)
            if payload is None:
                self.returncode = 0
                return 0
            with self.path.open("ab") as stream:
                stream.write(payload)
        self.now = end
        raise subprocess.TimeoutExpired(self.args, timeout)


class OpenCodeBackgroundWaitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("Do the work")
        self.script = self.root / "agent.py"
        self.validator = self.root / "validate.py"
        self.validator.write_text("from pathlib import Path; Path('validated').touch()")
        self.config = {
            "defaults": {"cwd": str(self.workspace), "results_dir": str(self.root / "results"),
                         "timeout_seconds": 5},
            "agents": {"test": {"kind": "opencode", "command": [sys.executable, str(self.script)],
                                 BACKGROUND_WAIT_TIMEOUT_KEY: 1}},
            "experiments": [{"name": "background-wait", "agent": "test", "prompt_file": str(self.prompt),
                             "successful_marker": "All Tests Complete",
                             "validation": {"command": [sys.executable, str(self.validator)]}}],
        }
        self.exp = self.config["experiments"][0]

    def simulated_wait(self, schedule, background_timeout=1):
        path = self.root / "stream.jsonl"
        proc = SimulatedProcess(path, schedule)
        with patch("agent_harness.opencode_wait.time.monotonic", side_effect=lambda: proc.now):
            try:
                result = wait_for_opencode(proc, path, timeout=10, background_timeout=background_timeout)
            except OpenCodeBackgroundWaitTimeout as exc:
                return proc, exc
        return proc, result

    def test_repeated_wait_announcements_do_not_extend_the_deadline(self):
        proc, error = self.simulated_wait([
            (0.25, event("background_wait", jobs=JOBS)),
            (0.75, event("background_wait", jobs=JOBS)),
            (1.25, event("background_wait", jobs=JOBS)),
        ])
        self.assertIsInstance(error, OpenCodeBackgroundWaitTimeout)
        self.assertEqual(proc.now, 1.25)
        self.assertEqual(error.jobs, JOBS)
        self.assertEqual(error.session_id, "root")

    def test_root_activity_clears_the_timer_until_the_next_wait(self):
        for activity in ("step_start", "tool_use", "text", "retry"):
            with self.subTest(activity=activity):
                _, result = self.simulated_wait([
                    (0.25, event("background_wait", jobs=JOBS)),
                    (1.0, event(activity)),
                    (2.0, event("background_wait", jobs=JOBS)),
                    (2.75, None),
                ])
                self.assertEqual(result, 0)

    def test_child_output_does_not_hide_a_stalled_root_wait(self):
        proc, error = self.simulated_wait([
            (0.25, event("background_wait", jobs=JOBS)),
            (1.0, event("text", session="child")),
        ])
        self.assertIsInstance(error, OpenCodeBackgroundWaitTimeout)
        self.assertEqual(proc.now, 1.25)

    def test_child_wait_and_final_text_alone_do_not_start_the_timer(self):
        _, result = self.simulated_wait([
            (0.25, event("text", part={"text": "All Tests Complete"})),
            (0.5, event("step_finish", part={"reason": "stop"})),
            (0.75, event("background_wait", session="child", jobs=JOBS)),
            (3.0, None),
        ])
        self.assertEqual(result, 0)

    def test_empty_job_list_clears_the_timer(self):
        _, result = self.simulated_wait([
            (0.25, event("background_wait", jobs=JOBS)),
            (1.0, event("background_wait", jobs=[])),
            (3.0, None),
        ])
        self.assertEqual(result, 0)

    def test_partial_lines_and_malformed_events_are_handled(self):
        payload = event("background_wait", jobs=JOBS)
        proc, error = self.simulated_wait([
            (0.25, b'not json\n[]\n{"type": []}\n' + payload[:20]),
            (0.5, payload[20:]),
            (1.0, b'{"type":"background_wait","jobs":"invalid"}\n'),
        ])
        self.assertIsInstance(error, OpenCodeBackgroundWaitTimeout)
        self.assertEqual(proc.now, 1.5)
        self.assertEqual(error.jobs, JOBS)

    def test_stalled_run_with_passing_validation_is_conditional_success(self):
        child = self.root / "child.py"
        child.write_text("""import signal, sys, time
from pathlib import Path
def cancel(*args):
    Path('child_cancelled').touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, cancel)
Path('child_ready').touch()
time.sleep(60)
""")
        self.config["agents"]["test"]["env"] = {"API_TOKEN": "private-job-token"}
        self.script.write_text(f"""import json, signal, subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, {str(child)!r}])
def cancel(*args):
    child.wait(timeout=2)
    Path('agent_cancelled').touch()
    sys.exit(143)
signal.signal(signal.SIGTERM, cancel)
while not Path('child_ready').exists():
    time.sleep(0.01)
def emit(value):
    print(json.dumps(dict(sessionID='root', **value)), flush=True)
emit(dict(type='text', part=dict(type='text', text='All Tests Complete')))
emit(dict(type='step_finish', part=dict(reason='stop')))
emit(dict(type='background_wait', jobs=[dict(id='sh_search', kind='shell', title='find / private-job-token')]))
time.sleep(60)
""")
        result = execute(self.config, self.exp, self.root)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["task_status"], "conditional_success")
        self.assertEqual(result["exit_code"], 143)
        self.assertLess(result["duration_seconds"], 5)
        self.assertIn("background jobs", result["timeout_reason"])
        self.assertEqual(result["opencode_background_wait"]["session_id"], "root")
        self.assertNotIn("private-job-token", repr(result["opencode_background_wait"]))
        self.assertTrue(result["successful_marker_found"])
        self.assertEqual(result["validation"]["status"], "passed")
        self.assertEqual(result["validation"]["trigger"], "after_agent_timeout")
        self.assertTrue((self.workspace / "validated").exists())
        self.assertTrue((self.workspace / "agent_cancelled").exists())
        self.assertTrue((self.workspace / "child_cancelled").exists())
        folder = Path(result["run_dir"])
        saved = json.loads((folder / "metadata.json").read_text())
        self.assertEqual(saved["timeout_reason"], result["timeout_reason"])
        self.assertEqual(saved["task_status"], "conditional_success")
        self.assertEqual(saved["attempts"][0]["task_status"], "conditional_success")
        self.assertEqual(saved["task_status_reason"], "Independent validation passed after agent timeout")
        self.assertEqual(json.loads((folder / "validation/metadata.json").read_text()), result["validation"])
        self.assertIn('"type": "background_wait"', (folder / "stdout.txt").read_text())

    def assert_natural_exit_and_validation(self):
        self.script.write_text("""import json, time
print(json.dumps(dict(type='text', sessionID='root', part=dict(type='text', text='All Tests Complete'))), flush=True)
print(json.dumps(dict(type='background_wait', sessionID='root', jobs=[dict(id='sh_done', kind='shell')])), flush=True)
time.sleep(0.05)
""")
        result = execute(self.config, self.exp, self.root)
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["task_status"], "passed")
        self.assertTrue((self.workspace / "validated").exists())
        self.assertNotIn("timeout_reason", result)

    def test_natural_exit_is_preserved_and_validation_runs(self):
        self.assert_natural_exit_and_validation()

    def test_zero_disables_the_watchdog(self):
        self.exp[BACKGROUND_WAIT_TIMEOUT_KEY] = 0
        self.assert_natural_exit_and_validation()

    def test_overall_timeout_still_applies_without_background_events(self):
        self.exp["timeout_seconds"] = 1
        self.script.write_text("import time; time.sleep(60)")
        self.validator.write_text("from pathlib import Path; assert Path('port_complete').exists()")
        result = execute(self.config, self.exp, self.root)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["exit_code"], -signal.SIGTERM)
        self.assertNotIn("opencode_background_wait", result)
        self.assertEqual(result["timeout_scope"], "run")
        self.assertEqual(result["validation"]["status"], "not_run")
        self.assertEqual(result["validation"]["reason"], result["timeout_reason"])
        self.assertNotIn("trigger", result["validation"])

    def test_marker_alone_cannot_recover_a_background_timeout(self):
        self.exp.pop("validation")
        self.script.write_text("""import json, time
print(json.dumps(dict(type='text', sessionID='root', part=dict(type='text', text='All Tests Complete'))), flush=True)
print(json.dumps(dict(type='background_wait', sessionID='root', jobs=[dict(id='sh_pending', kind='shell')])), flush=True)
time.sleep(60)
""")
        result = execute(self.config, self.exp, self.root)
        self.assertEqual(result["status"], "timeout")
        self.assertTrue(result["successful_marker_found"])
        self.assertEqual(result["task_status"], "failed")
        self.assertNotIn("validation", result)

    def test_timeout_configuration_precedence_and_default_are_visible_in_dry_run(self):
        agent = self.config["agents"]["test"]
        agent.pop(BACKGROUND_WAIT_TIMEOUT_KEY)
        for target, value, expected in (
            (None, None, 300),
            (self.config["defaults"], 60, 60),
            (agent, 30, 30),
            (self.exp, 10, 10),
            (self.exp, 0, 0),
        ):
            with self.subTest(value=value):
                if target is not None:
                    target[BACKGROUND_WAIT_TIMEOUT_KEY] = value
                result = execute(self.config, self.exp, self.root, dry_run=True)
                self.assertEqual(result[BACKGROUND_WAIT_TIMEOUT_KEY], expected)
        self.assertFalse((self.root / "results").exists())

    def test_invalid_timeout_is_rejected_before_resetting_the_project(self):
        previous = self.workspace / "previous.txt"
        previous.write_text("keep")
        self.exp.update(sandbox_dir=str(self.workspace), initial_project_tarball=str(self.root / "seed.tar"))
        for value in (-1, True, False, 1.5, "60", None):
            with self.subTest(value=value):
                self.exp[BACKGROUND_WAIT_TIMEOUT_KEY] = value
                with patch("agent_harness.runner.prepare_project") as reset:
                    result = execute(self.config, self.exp, self.root)
                self.assertEqual(result["task_status"], "failed")
                self.assertIn(BACKGROUND_WAIT_TIMEOUT_KEY, result["launch_error"])
                reset.assert_not_called()
                self.assertEqual(previous.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
