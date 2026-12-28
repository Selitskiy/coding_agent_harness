import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent_harness.cli import _print_diagnostics
from agent_harness.runner import execute
from agent_harness.source_progress import SourceProgress, warning_policy


def call(identity):
    return {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": identity, "name": "Bash", "input": {"command": "secret"}}]}}


class SourceProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.workspace = self.root / "workspace"
        self.src = self.workspace / "src"
        self.src.mkdir(parents=True)
        self.file = self.src / "kernel.cxx"
        self.file.write_text("before")
        self.log = self.root / "stdout.txt"
        self.log.touch()
        self.policy = {"directory": "src", "after_seconds": 60, "tool_calls": 2}
        self.data = {"workspace_root": str(self.workspace), "source_progress_warning_policy": self.policy}

    def append(self, *events):
        with self.log.open("a") as stream:
            for event in events:
                print(json.dumps(event), file=stream)

    def test_policy(self):
        self.assertIsNone(warning_policy({}))
        self.assertEqual(warning_policy({"source_progress_warning": self.policy}), self.policy)
        for change in ({"directory": "../x"}, {"directory": "/tmp"}, {"after_seconds": False},
                       {"tool_calls": 0}, {"after_seconds": 1.2}, {"other": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                warning_policy({"source_progress_warning": self.policy | change})

    def test_both_limits_partial_records_duplicate_ids_and_no_build_noise(self):
        with patch("agent_harness.source_progress.time.monotonic", side_effect=[0, 30, 60, 90, 120]), \
                contextlib.redirect_stderr(io.StringIO()) as output:
            monitor = SourceProgress(self.data, self.log)
            self.append(call("one"), call("one"), {"type": "result", "result": "done"})
            (self.src / "build_cuda").mkdir()
            (self.src / "build_cuda/generated.cu").touch()
            (self.src / "ignored.log").touch()
            (self.src / "link.cu").symlink_to(self.file)
            monitor.poll()
            partial = json.dumps(call("two"))
            with self.log.open("a") as stream:
                stream.write('broken\n[]\n' + partial[:30])
            monitor.poll()
            self.assertNotIn("source_progress_warning", self.data)
            with self.log.open("a") as stream:
                stream.write(partial[30:] + "\n")
            monitor.poll()
            monitor.poll()
        self.assertEqual(output.getvalue().count("Source progress warning"), 1)
        self.assertNotIn("secret", output.getvalue())
        self.assertEqual(self.data["source_progress_warning"],
                         {"directory": "src", "unchanged_seconds": 90, "tool_calls": 2})

    def test_real_edits_restart_time_and_call_counts(self):
        with patch("agent_harness.source_progress.time.monotonic", side_effect=range(0, 241, 30)), \
                contextlib.redirect_stderr(io.StringIO()):
            monitor = SourceProgress(self.data, self.log)
            self.append(call("one"), call("two"))
            monitor.poll()
            self.assertNotIn("source_progress_warning", self.data)
            self.file.write_text("different source")
            monitor.poll()
            (self.src / "new.h").touch()
            monitor.poll()
            self.file.unlink()
            monitor.poll()
            (self.src / "CMakeLists.txt").touch()
            monitor.poll()
            self.append({"type": "item.started", "item": {"type": "command_execution", "id": "three"}},
                        {"type": "item.completed", "item": {"type": "command_execution", "id": "three"}})
            monitor.poll()
            monitor.poll()
            self.assertNotIn("source_progress_warning", self.data)
            self.append({"type": "tool_use", "part": {"callID": "four"}})
            monitor.poll()
        self.assertEqual(self.data["source_progress_warning"]["unchanged_seconds"], 90)
        self.assertEqual(self.data["source_progress_warning"]["tool_calls"], 2)

    def test_unknown_source_and_symlink_are_not_stagnation(self):
        with patch("agent_harness.source_progress.time.monotonic", side_effect=[0, 60, 120, 180]):
            monitor = SourceProgress(self.data, self.log)
            self.append(call("one"), call("two"))
            backup = self.root / "backup"
            self.src.rename(backup)
            monitor.poll()
            self.src.symlink_to(backup, target_is_directory=True)
            monitor.poll()
            self.src.unlink()
            backup.rename(self.src)
            monitor.poll()
        self.assertNotIn("source_progress_warning", self.data)

    def test_wait_does_not_renew_timeout(self):
        class FakeProcess:
            now = 0
            def wait(self, timeout):
                self.now += timeout
                raise subprocess.TimeoutExpired("fake", timeout)

        proc = FakeProcess()
        with patch("agent_harness.source_progress.time.monotonic", side_effect=lambda: proc.now), \
                contextlib.redirect_stderr(io.StringIO()):
            monitor = SourceProgress(self.data, self.log)
            self.append(call("one"), call("two"))
            with self.assertRaises(subprocess.TimeoutExpired):
                monitor.wait(proc, 75)
        self.assertEqual(proc.now, 75)
        self.assertEqual(self.data["source_progress_warning"]["unchanged_seconds"], 60)

    def test_live_warning_before_exit_and_passing_validation(self):
        prompt = self.root / "prompt"
        prompt.write_text("Run the task")
        script = self.root / "agent.py"
        script.write_text(f"""import json, sys, time
from pathlib import Path
sys.stdin.read()
print(json.dumps({call('one')!r}), flush=True)
print(json.dumps({call('two')!r}), flush=True)
for _ in range(80):
    if list(Path({str(self.root)!r}).glob("results/*/source-progress-warning.json")):
        break
    time.sleep(.05)
else:
    sys.exit(2)
print(json.dumps({{"type": "result", "result": "done", "is_error": False}}))
""")
        config = {"defaults": {"cwd": str(self.workspace), "results_dir": str(self.root / "results"),
                               "timeout_seconds": 8},
                  "agents": {"test": {"kind": "claude", "command": [sys.executable, str(script)]}}}
        exp = {"name": "progress", "agent": "test", "prompt_file": str(prompt),
               "source_progress_warning": dict(self.policy, after_seconds=1),
               "validation": {"command": [sys.executable, "-c", "pass"]}}
        self.assertEqual(execute(config, exp, self.root, dry_run=True)["source_progress_warning_policy"],
                         exp["source_progress_warning"])
        with contextlib.redirect_stderr(io.StringIO()) as live:
            result = execute(config, exp, self.root)
        self.assertEqual(result["task_status"], "passed")
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("Source progress warning", live.getvalue())
        path = Path(result["run_dir"])
        warning = json.loads((path / "source-progress-warning.json").read_text())
        self.assertEqual(warning["tool_calls"], 2)
        self.assertEqual(json.loads((path / "metadata.json").read_text())["attempts"][0]["source_progress_warning"],
                         warning)
        final = io.StringIO()
        _print_diagnostics(result, final)
        self.assertIn("Source progress warning", final.getvalue())
        self.assertNotIn("secret", final.getvalue())
