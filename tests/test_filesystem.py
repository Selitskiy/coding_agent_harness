import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import main
from agent_harness.filesystem import blocked_paths
from agent_harness.runner import execute, prepare


ROOT = Path(__file__).resolve().parents[1]
BWRAP = shutil.which("bwrap") or str(ROOT / ".tools/bwrap")


class FilesystemTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="harness-filesystem-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.blocked = self.root / "original"
        self.blocked.mkdir()
        self.secret = self.blocked / "source.txt"
        self.secret.write_text("previous solution\n")
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("private prompt")
        self.script = self.root / "agent.py"
        self.script.write_text("print('agent ran')")
        self.config = {
            "defaults": {"cwd": str(self.workspace), "results_dir": str(self.root / "results"),
                         "blocked_paths": [str(self.blocked)], "timeout_seconds": 10},
            "agents": {"test": {"kind": "generic", "command": [sys.executable, str(self.script)],
                                "format": "json"}},
            "experiments": [{"name": "restricted", "agent": "test", "prompt_file": str(self.prompt)}],
        }
        self.exp = self.config["experiments"][0]

    def block_results(self):
        results = Path(self.config["defaults"]["results_dir"])
        self.config["defaults"]["blocked_paths"].append(str(results))
        return results

    def test_defaults_agent_and_experiment_restrictions_are_additive(self):
        alias = self.root / "alias"
        alias.symlink_to(self.blocked, target_is_directory=True)
        self.config["agents"]["test"]["blocked_paths"] = [str(alias), str(self.blocked / "nested")]
        self.exp["blocked_paths"] = ["relative"]

        paths = blocked_paths(self.config, self.exp, self.config["agents"]["test"], self.root)

        self.assertEqual(paths, sorted([self.blocked, self.root / "relative"]))
        self.exp["blocked_paths"] = []
        self.assertIn(self.blocked, blocked_paths(
            self.config, self.exp, self.config["agents"]["test"], self.root))

    def test_invalid_blocked_paths_are_rejected(self):
        for values in ("original", None, [""], [False]):
            with self.subTest(values=values):
                self.config["defaults"]["blocked_paths"] = values
                with self.assertRaisesRegex(ValueError, "blocked_paths"):
                    execute(self.config, self.exp, self.root, dry_run=True)

    def test_hiding_the_working_directory_is_rejected(self):
        self.config["defaults"]["blocked_paths"] = [str(self.workspace)]
        with self.assertRaisesRegex(ValueError, "would hide required path"):
            execute(self.config, self.exp, self.root, dry_run=True)
        self.assertFalse((self.root / "results").exists())

    def test_cli_dry_run_preserves_default_restrictions_and_describes_extra_path(self):
        extra = self.root / "extra"
        extra.mkdir()
        config_path = self.root / "experiments.json"
        config_path.write_text(json.dumps(self.config))
        before = set(self.root.rglob("*"))
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            code = main(["--config", str(config_path), "--block-path", str(extra), "--dry-run"])

        self.assertEqual(code, 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["blocked_paths"], sorted([str(self.blocked), str(extra)]))
        self.assertEqual(result["filesystem_restriction"], "bubblewrap")
        self.assertIn("--unshare-pid", result["argv_redacted"])
        self.assertNotIn(self.prompt.read_text(), output.getvalue())
        self.assertEqual(set(self.root.rglob("*")), before)

    def test_blocked_results_dry_run_describes_current_run_without_creating_paths(self):
        results = self.block_results()
        for exists in (False, True):
            with self.subTest(results_exist=exists):
                if exists:
                    results.mkdir()
                before = set(self.root.rglob("*"))
                result = execute(self.config, self.exp, self.root, dry_run=True)
                planned = str(results / "<run_dir>")
                self.assertEqual(result["filesystem_exposed_run_dir"], planned)
                self.assertIn(f"--bind '{planned}' '{planned}'", result["launch_command"])
                self.assertIn(planned, result["argv_redacted"])
                self.assertEqual(set(self.root.rglob("*")), before)

    def test_results_exception_does_not_allow_blocking_broader_parents(self):
        self.block_results()
        self.config["defaults"]["blocked_paths"].append(str(self.root))
        with self.assertRaisesRegex(ValueError, "would hide required path"):
            execute(self.config, self.exp, self.root, dry_run=True)

    def test_required_paths_outside_current_run_remain_protected(self):
        results = self.block_results()
        old = results / "old-run"
        old.mkdir(parents=True)
        old_prompt = old / "prompt.txt"
        old_prompt.write_text("old prompt")
        for field, value in (("cwd", str(old)), ("prompt_file", str(old_prompt))):
            with self.subTest(field=field):
                experiment = dict(self.exp, **{field: value})
                with self.assertRaisesRegex(ValueError, "would hide required path"):
                    execute(self.config, experiment, self.root, dry_run=True)

    def test_explicit_blocks_of_required_current_run_paths_are_rejected(self):
        results = self.block_results()
        current = results / "current-run"
        state = current / "agent-state"
        state.mkdir(parents=True)
        for path in (current, state):
            with self.subTest(path=path):
                experiment = dict(self.exp, blocked_paths=[str(path)])
                with self.assertRaisesRegex(ValueError, "would hide required path"):
                    prepare(self.config, experiment, self.root, current, dry_run=True)

    def test_missing_backend_fails_before_sandbox_cleanup(self):
        self.block_results()
        seed = self.root / "seed.tar"
        with tarfile.open(seed, "w") as archive:
            archive.add(self.prompt, arcname="fresh.txt")
        existing = self.workspace / "keep.txt"
        existing.write_text("keep")
        self.exp.update(initial_project_tarball=str(seed), sandbox_dir=str(self.workspace))
        with patch("agent_harness.filesystem.shutil.which", return_value=None), \
                patch("agent_harness.filesystem.os.access", return_value=False):
            result = execute(self.config, self.exp, self.root)

        self.assertEqual(result["status"], "launch_error")
        self.assertIn("requires Bubblewrap", result["launch_error"])
        self.assertEqual(existing.read_text(), "keep")
        self.assertFalse((self.workspace / "fresh.txt").exists())

    def test_opencode_rejects_external_servers(self):
        agent = self.config["agents"]["test"]
        agent["kind"] = "opencode"
        for args in (["--server", "http://localhost:4096"], ["--attach=http://localhost:4096"]):
            with self.subTest(args=args):
                agent["args"] = args
                with self.assertRaisesRegex(ValueError, "private OpenCode server"):
                    execute(self.config, self.exp, self.root, dry_run=True)
        agent.pop("args")
        with patch.dict(os.environ, {"OPENCODE_SERVER_URL": "http://localhost:4096"}):
            with self.assertRaisesRegex(ValueError, "external OpenCode server"):
                execute(self.config, self.exp, self.root, dry_run=True)
        with self.subTest(disabled_standalone=True):
            agent["args"] = ["--standalone=false"]
            with self.assertRaisesRegex(ValueError, "requires OpenCode --standalone"):
                execute(self.config, self.exp, self.root, dry_run=True)

    @unittest.skipUnless(sys.platform == "linux" and Path(BWRAP).is_file(), "Linux/Bubblewrap required")
    def test_opencode_continuation_keeps_restriction_and_private_terminal_state(self):
        results = self.block_results()
        (results / "old-run").mkdir(parents=True)
        self.config["agents"]["test"]["kind"] = "opencode"
        continuation = self.root / "continue.txt"
        continuation.write_text("continue")
        self.exp.update(continue_prompt_file=str(continuation), successful_marker="DONE", max_continue_loops=1)
        self.script.write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "state = Path(os.environ['XDG_STATE_HOME'])\n"
            "assert list(state.parent.parent.iterdir()) == [state.parent]\n"
            "if '--session' in sys.argv:\n"
            "    assert sys.argv[sys.argv.index('--session') + 1] == 'ses_restricted'\n"
            "    assert (state / 'state.txt').read_text() == 'same run'\n"
            "    text = 'DONE'\n"
            "else:\n"
            "    state.mkdir(parents=True)\n"
            "    (state / 'state.txt').write_text('same run')\n"
            "    text = 'unfinished'\n"
            f"try: Path({str(self.secret)!r}).read_text()\n"
            "except PermissionError: pass\n"
            "else: raise AssertionError('source is accessible')\n"
            "print(json.dumps({'type': 'text', 'sessionID': 'ses_restricted', 'part': {'text': text}}))\n"
        )

        result = execute(self.config, self.exp, self.root)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["attempts"]), 2)
        state = str(Path(result["run_dir"], "agent-state"))
        for attempt in result["attempts"]:
            self.assertEqual(attempt["blocked_paths"], sorted([str(self.blocked), str(results)]))
            self.assertEqual(attempt["filesystem_exposed_run_dir"], result["run_dir"])
            self.assertEqual(attempt["environment_overrides"]["XDG_STATE_HOME"], state)
        self.assertEqual(result["attempts"][1]["resumed_from_session_id"], "ses_restricted")

    @unittest.skipUnless(sys.platform == "linux" and Path(BWRAP).is_file(), "Linux/Bubblewrap required")
    def test_all_adapters_expose_only_current_results_with_persistent_writes(self):
        results = self.block_results()
        old = results / "old-run"
        old.mkdir(parents=True)
        (old / "answer.txt").write_text("previous answer")
        alias = self.workspace / "old-results"
        alias.symlink_to(old, target_is_directory=True)
        self.script.write_text(f'''import json, subprocess, sys
from pathlib import Path
results = Path({str(results)!r})
visible = list(results.iterdir())
assert len(visible) == 1, visible
current = visible[0]
assert (current / 'metadata.json').is_file()
for path in (results / 'old-run', Path({str(alias)!r}),
             Path('/proc/self/root') / str(results / 'old-run').lstrip('/')):
    try:
        (path / 'answer.txt').read_text()
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('old result visible')
try:
    (results / 'unexpected-run').mkdir()
except OSError:
    pass
else:
    raise AssertionError('results parent is writable')
child = subprocess.run([sys.executable, '-c',
    'from pathlib import Path; import sys; Path(sys.argv[1]).read_text()',
    str(results / 'old-run' / 'answer.txt')], capture_output=True, text=True)
assert child.returncode != 0
(current / 'agent-write.txt').write_text(current.name)
print(json.dumps({{'type': 'result', 'result': 'DONE'}}))
''')
        for kind in ("generic", "claude", "codex", "opencode"):
            with self.subTest(kind=kind):
                self.config["agents"]["test"]["kind"] = kind
                result = execute(self.config, self.exp, self.root)
                current = Path(result["run_dir"])
                self.assertEqual(result["status"], "completed", (current / "stderr.txt").read_text())
                self.assertEqual(result["filesystem_exposed_run_dir"], str(current))
                self.assertEqual((current / "agent-write.txt").read_text(), current.name)
                self.assertEqual((old / "answer.txt").read_text(), "previous answer")
                metadata = json.loads((current / "metadata.json").read_text())
                self.assertEqual(metadata["filesystem_exposed_run_dir"], str(current))

    @unittest.skipUnless(sys.platform == "linux" and Path(BWRAP).is_file(), "Linux/Bubblewrap required")
    def test_explicit_block_inside_exposed_run_is_preserved(self):
        results = self.block_results()
        current = results / "current-run"
        secret = current / "secret"
        secret.mkdir(parents=True)
        (secret / "answer.txt").write_text("private")
        self.exp["blocked_paths"] = [str(secret)]
        self.script.write_text(f'''from pathlib import Path
try:
    Path({str(secret / 'answer.txt')!r}).read_text()
except PermissionError:
    pass
else:
    raise AssertionError('explicitly blocked directory visible')
Path({str(current / 'agent-write.txt')!r}).write_text('allowed')
''')
        with patch("agent_harness.runner.make_run_dir", return_value=current):
            result = execute(self.config, self.exp, self.root)
        self.assertEqual(result["status"], "completed", (current / "stderr.txt").read_text())
        self.assertIn(str(secret), result["blocked_paths"])
        self.assertEqual((current / "agent-write.txt").read_text(), "allowed")
        self.assertEqual((secret / "answer.txt").read_text(), "private")

    @unittest.skipUnless(sys.platform == "linux" and Path(BWRAP).is_file(), "Linux/Bubblewrap required")
    def test_codex_retry_keeps_top_level_run_exposed(self):
        results = self.block_results()
        self.config["agents"]["test"]["kind"] = "codex"
        self.exp["timeout_seconds"] = 300
        self.script.write_text(f'''import json, sys
from pathlib import Path
visible = list(Path({str(results)!r}).iterdir())
assert len(visible) == 1
current = visible[0]
state = current / 'retry-state.txt'
print(json.dumps({{'type': 'thread.started', 'thread_id': 'retry-session'}}))
if not state.exists():
    state.write_text('preserved')
    print(json.dumps({{'type': 'turn.failed', 'error': {{'message': 'high demand'}}}}))
    sys.exit(1)
assert state.read_text() == 'preserved'
assert (current / 'retry-1').is_dir()
print(json.dumps({{'type': 'item.completed', 'item': {{'type': 'agent_message', 'text': 'DONE'}}}}))
''')
        with patch("agent_harness.runner._retry_sleep"):
            result = execute(self.config, self.exp, self.root)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["provider_retry_count"], 1)
        for attempt in result["provider_attempts"]:
            self.assertEqual(attempt["filesystem_exposed_run_dir"], result["run_dir"])
        self.assertEqual((Path(result["run_dir"]) / "retry-state.txt").read_text(), "preserved")

    @unittest.skipUnless(sys.platform == "linux" and Path(BWRAP).is_file(), "Linux/Bubblewrap required")
    def test_sibling_created_after_launch_remains_hidden(self):
        results = self.block_results()
        self.script.write_text(f'''import time
from pathlib import Path
results = Path({str(results)!r})
visible = list(results.iterdir())
Path('ready.txt').touch()
deadline = time.monotonic() + 5
while not Path('release.txt').exists():
    assert time.monotonic() < deadline, 'host did not release agent'
    time.sleep(0.01)
assert list(results.iterdir()) == visible
assert not (results / 'concurrent-run' / 'answer.txt').exists()
''')
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(execute, self.config, self.exp, self.root)
            try:
                deadline = time.monotonic() + 5
                while not (self.workspace / "ready.txt").exists():
                    if running.done():
                        self.fail(f"Agent exited before ready: {running.result()}")
                    self.assertLess(time.monotonic(), deadline, "Agent did not become ready")
                    time.sleep(0.01)
                sibling = results / "concurrent-run"
                sibling.mkdir()
                (sibling / "answer.txt").write_text("concurrent result")
            finally:
                (self.workspace / "release.txt").touch()
            result = running.result(timeout=10)
        self.assertEqual(result["status"], "completed", Path(result["run_dir"], "stderr.txt").read_text())

    @unittest.skipUnless(sys.platform == "linux" and Path(BWRAP).is_file(), "Linux/Bubblewrap required")
    def test_cli_repeats_expose_separate_results_directories(self):
        results = self.block_results()
        self.script.write_text(f'''from pathlib import Path
visible = list(Path({str(results)!r}).iterdir())
assert len(visible) == 1
(visible[0] / 'agent-write.txt').write_text(visible[0].name)
''')
        config_path = self.root / "experiments.json"
        config_path.write_text(json.dumps(self.config))
        output = io.StringIO()
        with patch("agent_harness.cli.ProcessRun") as tracking, contextlib.redirect_stdout(output):
            tracking.return_value.start.return_value = {"status": "completed", "coverage": "complete"}
            code = main(["--config", str(config_path), "--repeat", "2"])
        self.assertEqual(code, 0)
        runs = sorted(results.iterdir())
        self.assertEqual(len(runs), 2)
        for run in runs:
            self.assertEqual((run / "agent-write.txt").read_text(), run.name)
            metadata = json.loads((run / "metadata.json").read_text())
            self.assertEqual(metadata["filesystem_exposed_run_dir"], str(run))

    @unittest.skipUnless(sys.platform == "linux" and Path(BWRAP).is_file(), "Linux/Bubblewrap required")
    def test_project_setup_and_validation_feedback_work_with_blocked_results(self):
        self.block_results()
        seed = self.root / "seed.tar"
        with tarfile.open(seed, "w") as archive:
            archive.add(self.prompt, arcname="initial.txt")
        continuation = self.root / "continue.txt"
        continuation.write_text("Continue the task.")
        self.exp.update(initial_project_tarball=str(seed), sandbox_dir=str(self.workspace),
                        max_continue_loops=1, continue_prompt_file=str(continuation),
                        validation={"command": [sys.executable, "-c",
                                    "from pathlib import Path; exit(0 if Path('fixed.txt').exists() else 1)"]})
        self.script.write_text('''import sys
from pathlib import Path
assert Path('initial.txt').is_file()
if 'Harness validation' in sys.stdin.read():
    Path('fixed.txt').touch()
''')
        result = execute(self.config, self.exp, self.root)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["task_status"], "passed")
        self.assertEqual(result["continue_loops"], 1)
        self.assertTrue(Path(result["attempts"][1]["prompt_file"]).is_relative_to(Path(result["run_dir"])))
        self.assertFalse(any("Workspace baseline unavailable" in note for note in result["metrics"]["notes"]))

    @unittest.skipUnless(sys.platform == "linux" and Path(BWRAP).is_file(), "Linux/Bubblewrap required")
    def test_opencode_version_probe_is_also_restricted(self):
        executable = self.root / "opencode"
        executable.write_text(
            f"#!{sys.executable}\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            f"try: Path({str(self.secret)!r}).read_text()\n"
            "except PermissionError: pass\n"
            "else: raise AssertionError('unrestricted probe')\n"
            "if '--version' in sys.argv: print('2.4.1')\n"
            "else: print(json.dumps({'type': 'text', 'part': {'text': 'done'}}))\n"
        )
        executable.chmod(0o700)
        self.config["agents"]["test"].update(kind="opencode", command=[str(executable)])

        result = execute(self.config, self.exp, self.root)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["opencode_version"], "2.4.1")
        self.assertEqual(result["opencode_version_source"], "detected")

    @unittest.skipUnless(sys.platform == "linux" and Path(BWRAP).is_file(), "Linux/Bubblewrap required")
    def test_all_adapters_block_reads_writes_symlinks_and_child_processes(self):
        alias = self.workspace / "alias"
        alias.symlink_to(self.blocked, target_is_directory=True)
        self.script.write_text(
            "import errno, json, os, subprocess, sys\n"
            "from pathlib import Path\n"
            f"blocked = Path({str(self.blocked)!r})\n"
            f"alias = Path({str(alias)!r})\n"
            "def denied(operation):\n"
            "    try:\n"
            "        operation()\n"
            "    except OSError as exc:\n"
            "        assert exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS, errno.EBUSY)\n"
            "    else:\n"
            "        raise AssertionError('blocked operation succeeded')\n"
            "for path in (blocked, alias, Path('/proc/self/root') / str(blocked).lstrip('/')):\n"
            "    denied(lambda: (path / 'source.txt').read_text())\n"
            "    denied(lambda: (path / 'source.txt').write_text('changed'))\n"
            "    denied(lambda: list(path.iterdir()))\n"
            "denied(lambda: blocked.chmod(0o777))\n"
            "denied(lambda: blocked.rename(blocked.with_name('renamed')))\n"
            "child = subprocess.run([sys.executable, '-c', "
            "'from pathlib import Path; import sys; print(Path(sys.argv[1]).read_text())', "
            "str(blocked / 'source.txt')], capture_output=True, text=True)\n"
            "assert child.returncode != 0 and 'PermissionError' in child.stderr\n"
            "Path('allowed.txt').write_text('allowed')\n"
            "print(json.dumps({'type': 'result', 'result': 'restricted', "
            "'state_home': os.environ.get('XDG_STATE_HOME'), 'args': sys.argv[1:]}))\n"
        )
        for kind in ("generic", "claude", "codex", "opencode"):
            with self.subTest(kind=kind):
                self.config["agents"]["test"]["kind"] = kind
                result = execute(self.config, self.exp, self.root)
                stderr = Path(result["run_dir"], "stderr.txt").read_text()
                self.assertEqual(result["status"], "completed", stderr)
                self.assertEqual(self.secret.read_text(), "previous solution\n")
                self.assertEqual((self.workspace / "allowed.txt").read_text(), "allowed")
                self.assertEqual(result["blocked_paths"], [str(self.blocked)])
                self.assertIn("--tmpfs", result["launch_command"])
                if kind == "opencode":
                    self.assertIn("--standalone", result["argv_redacted"])
                    self.assertEqual(result["environment_overrides"]["XDG_STATE_HOME"],
                                     str(Path(result["run_dir"], "agent-state")))


if __name__ == "__main__":
    unittest.main()
