"""Live monitoring without a model, network or GPU."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from agent_harness.runner import execute
from agent_harness.source_progress import SourceProgress
from agent_harness.watchdog import Watchdog, WatchdogIntervention, watchdog_policy


def failure_events(kind, identity, command="private command", error="error: private diagnostic"):
    if kind == "claude":
        return [{"type": "assistant", "message": {"content": [
                    {"type": "tool_use", "id": identity, "input": {"command": command}}]}},
                {"type": "user", "message": {"content": [
                    {"type": "tool_result", "tool_use_id": identity, "content": error}]}}]
    if kind == "codex":
        return [{"type": "item.completed", "item": {"id": identity, "type": "command_execution",
                                                     "command": command, "aggregated_output": error}}]
    return [{"type": "tool_use", "part": {"callID": identity, "state": {
        "status": "error", "input": {"command": command}, "error": error}}}]


class WatchdogTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name).resolve()
        self.workspace = self.root / "workspace"
        self.project = self.workspace / "FCS-GPU-Cuda"
        self.project.mkdir(parents=True)
        self.source = self.project / "kernel.cxx"
        self.source.write_text("before")
        self.out = self.root / "stdout.txt"
        self.out.touch()
        self.err = self.root / "stderr.txt"
        self.err.touch()
        self.settings = dict(poll_interval_seconds=1, source_integrity=dict(persistence_seconds=3),
                             debug_loop=dict(unchanged_source_seconds=5, repeated_command_threshold=3,
                                             repeated_error_threshold=3), inactivity=dict(timeout_seconds=10))
        self.now = 0
        self.proc = Mock(pid=42)
        self.proc.poll.return_value = None
        for target, options in (("agent_harness.source_progress.time.monotonic", dict(side_effect=lambda: self.now)),
                                ("agent_harness.watchdog.has_live_child", dict(return_value=False))):
            p = patch(target, **options)
            self.addCleanup(p.stop)
            self.child = p.start()
        self.log = io.StringIO()
        redirect = contextlib.redirect_stderr(self.log)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def start(self, kind="claude", *, cooldown=0, can_resume=True, **extra):
        self.now = 0
        self.out.write_text("")
        self.data = dict(workspace_root=str(self.workspace), adapter_kind=kind,
                         watchdog_policy=watchdog_policy({"watchdog": self.settings}), **extra)
        self.wd = Watchdog(self.data, self.out, can_resume=lambda session: can_resume, cooldown_until=cooldown)
        self.monitor = SourceProgress(self.data, self.out, watchdog=self.wd)
        self.wd.proc = self.proc

    def poll(self, now, *events):
        self.now = now
        with self.out.open("a") as stream:
            for event in events:
                print(json.dumps(event), file=stream)
        self.monitor.poll()

    def events(self):
        return self.data.get("watchdog_events", [])

    def test_policy_and_bundled_defaults(self):
        self.assertIsNone(watchdog_policy({}))
        self.assertIsNone(watchdog_policy({"watchdog": {"enabled": False}}))
        experiment = json.loads((Path(__file__).resolve().parents[1] / "configs/experiments.json").read_text())["experiments"][0]
        self.assertNotIn("invocation_timeout_seconds", experiment)
        self.assertEqual(watchdog_policy(experiment), watchdog_policy({"watchdog": {"enabled": True}}))
        for bad in (None, True, {"enabled": 1}, {"extra": 1}, {"poll_interval_seconds": 0},
                    {"inactivity": {"timeout_seconds": True}}, {"source_integrity": []},
                    {"debug_loop": {"repeated_error_threshold": 1}}, {"intervention_cooldown_seconds": -1}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "watchdog"):
                watchdog_policy({"watchdog": bad})

    def test_independent_persistence_transient_links_and_scan_errors(self):
        self.start()
        a, b = self.project / "a", self.project / "b"
        a.symlink_to("missing")
        self.poll(1)
        a.unlink()
        b.symlink_to(self.source)
        self.poll(3)
        self.poll(4)
        with patch("agent_harness.watchdog.source_violations", side_effect=FileNotFoundError):
            self.poll(5)
        self.poll(6)
        a.symlink_to(self.source)
        self.poll(8)
        self.assertEqual(self.events(), [])
        with self.assertRaises(WatchdogIntervention):
            self.poll(9)
        self.assertEqual(self.events(), [dict(kind="source_integrity", action="intervene",
                                              persistent_seconds=3, errors=["symlink at 'b'"])])
        self.assertTrue(b.is_symlink())
        self.assertEqual(self.source.read_text(), "before")

    def test_build_exclusions_cooldown_and_last_attempt(self):
        build = self.project / "build_omp"
        build.mkdir()
        (build / "allowed").symlink_to(self.source)
        (build / "CMakeCache.txt").touch()
        self.start()
        self.poll(4)
        self.assertFalse(self.events())
        (self.project / "CMakeFiles").mkdir()
        self.start(cooldown=7)
        self.poll(3)
        self.assertFalse(self.events())
        with self.assertRaises(WatchdogIntervention):
            self.poll(7)
        self.start(can_resume=False)
        self.poll(3)
        self.poll(4)
        self.assertEqual([e["action"] for e in self.events()], ["warn"])
        self.assertIn("CMakeFiles", self.events()[0]["errors"][0])

    def test_warning_for_repeated_matching_errors_across_adapters(self):
        for kind in ("claude", "codex", "opencode"):
            with self.subTest(kind=kind):
                self.start(kind)
                for n in (1, 2, 3):
                    self.poll(n, *failure_events(kind, str(n)))
                self.poll(4)
                self.assertFalse(self.events())
                self.child.return_value = True
                self.poll(5)
                self.assertFalse(self.events())
                self.child.return_value = False
                self.poll(6)
                self.poll(7)
                self.assertEqual(self.events(), [dict(kind="debug_loop", action="warn", unchanged_seconds=6,
                                                      command_count=3, error_count=3)])
                self.assertNotIn("private", self.log.getvalue())
                self.assertNotIn("private", (self.root / "watchdog.json").read_text())

    def test_changes_novel_diagnostics_and_duplicate_results_reset_or_suppress_loops(self):
        self.start()
        for n in (1, 2, 3):
            self.poll(n, *failure_events("claude", str(n)))
        self.source.write_text("after")
        self.poll(4)
        self.poll(9, *failure_events("claude", "4"))
        self.poll(10, *failure_events("claude", "4"))
        self.poll(11, *failure_events("claude", "5"))
        self.poll(12, *failure_events("claude", "6", "different command"))
        self.poll(13, *failure_events("claude", "7", error="error: new issue"))
        self.poll(14, *failure_events("claude", "8"))
        self.assertFalse(self.events())

    def test_inactivity_requires_silence_and_no_live_command(self):
        self.start()
        self.poll(9, {"type": "text"})
        self.err.write_text("working")
        self.poll(18)
        self.poll(27, failure_events("claude", "a")[0])
        self.poll(38)
        self.poll(39, failure_events("claude", "a")[1])
        self.child.return_value = True
        self.poll(49)
        self.child.return_value = False
        self.poll(58)
        self.assertFalse(self.events())
        self.poll(59)
        self.poll(70)
        self.assertEqual(self.events(), [dict(action="warn", kind="inactivity", inactive_seconds=10)])

    def test_existing_warning_does_not_stop_polling_or_extend_deadline(self):
        self.start(source_progress_warning_policy=dict(directory="FCS-GPU-Cuda", after_seconds=1, tool_calls=1))
        self.poll(1, failure_events("claude", "c")[0])
        self.assertIn("source_progress_warning", self.data)
        (self.project / "link").symlink_to(self.source)

        def wait(timeout):
            self.now += timeout
            raise subprocess.TimeoutExpired("fake", timeout)

        self.proc.wait.side_effect = wait
        with self.assertRaises(WatchdogIntervention):
            self.monitor.wait(self.proc, 6)
        self.assertEqual(self.now, 5)
        (self.project / "link").unlink()
        with self.assertRaises(subprocess.TimeoutExpired):
            self.monitor.wait(self.proc, 4.5)
        self.assertEqual(self.now, 9.5)


class WatchdogRunnerTests(unittest.TestCase):
    def test_agent_cleanup_can_repair_violation_before_recovery_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            prompt = root / "prompt"
            prompt.write_text("task")
            agent = root / "agent.py"
            agent.write_text("""import signal, time
from pathlib import Path
link = Path("temporary")
def cleanup(*args):
    link.unlink()
    raise SystemExit(0)
signal.signal(signal.SIGTERM, cleanup)
link.symlink_to("missing")
print("DONE", flush=True)
time.sleep(30)
""")
            config = {"defaults": {"cwd": str(workspace), "results_dir": str(root / "results")},
                      "agents": {"fixture": {"command": [sys.executable, str(agent)]}}}
            exp = dict(name="cleanup", agent="fixture", prompt_file=str(prompt), continue_prompt_file=str(prompt),
                       successful_marker="DONE", timeout_seconds=9, max_continue_loops=1,
                       validation={"command": ["/bin/true"]},
                       watchdog={"poll_interval_seconds": 1, "source_integrity": {"persistence_seconds": 1}})
            with contextlib.redirect_stderr(io.StringIO()):
                result = execute(config, exp, root)
            self.assertEqual(result["status"], "watchdog_intervention")
            self.assertFalse(result["successful_marker_found"])
            self.assertEqual(result["source_integrity"]["status"], "passed")
            self.assertEqual(result["validation"]["trigger"], "after_agent_watchdog_intervention")
            self.assertEqual(result["continue_loops"], 0)
            self.assertEqual(result["task_status"], "conditional_success")

    def test_codex_and_opencode_recover_same_session_with_no_time_cap(self):
        for kind in ("codex", "opencode"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                workspace = root / "workspace"
                workspace.mkdir()
                prompt = root / "task"
                prompt.write_text("Please work")
                agent = root / "agent.py"
                agent.write_text("""import json, sys, time
from pathlib import Path
codex = sys.argv[1] == "codex"
prompt = sys.stdin.read() if codex else sys.argv[-1]
flag = "resume" if codex else "--session"
sid = "test-session-123"
link = Path("disallowed")
print(json.dumps(dict(type="thread.started", thread_id=sid) if codex else
                 dict(type="step_start", sessionID=sid)), flush=True)
if flag not in sys.argv:
    link.symlink_to("target")
    time.sleep(30)
else:
    assert sys.argv[sys.argv.index(flag)+1] == sid
    assert "disallowed" in prompt and "persisted" in prompt
    link.unlink()
""")
                config = {"defaults": {"cwd": str(workspace), "results_dir": str(root / "results")},
                          "agents": {"fixture": {"kind": kind, "command": [sys.executable, str(agent), kind],
                                                 "env": {"HOME": str(root)}}}}
                exp = dict(name="test", agent="fixture", prompt_file=str(prompt), continue_prompt_file=str(prompt),
                           timeout_seconds=9, max_continue_loops=1, validation={"command": ["/bin/true"]},
                           watchdog={"poll_interval_seconds": 1, "source_integrity": {"persistence_seconds": 1}})
                plan = execute(config, exp, root, dry_run=True)
                self.assertNotIn("invocation_timeout_seconds", plan)
                self.assertEqual(plan["watchdog_policy"]["poll_interval_seconds"], 1)
                self.assertFalse((root / "results").exists())
                with contextlib.redirect_stderr(io.StringIO()):
                    result = execute(config, exp, root)
                self.assertEqual(result["task_status"], "passed", result.get("launch_error"))
                first, last = result["attempts"]
                self.assertEqual(first["status"], "watchdog_intervention")
                self.assertEqual(first["validation"]["status"], "not_run")
                self.assertEqual(first["process_cleanup"]["status"], "completed")
                self.assertEqual(last["resumed_from_session_id"], "test-session-123")
                self.assertFalse((workspace / "disallowed").is_symlink())
