import contextlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import main
from agent_harness.filesystem import blocked_paths
from agent_harness.runner import execute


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

    def test_missing_backend_fails_before_sandbox_cleanup(self):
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
        self.config["agents"]["test"]["kind"] = "opencode"
        continuation = self.root / "continue.txt"
        continuation.write_text("continue")
        self.exp.update(continue_prompt_file=str(continuation), successful_marker="DONE", max_continue_loops=1)
        self.script.write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "state = Path(os.environ['XDG_STATE_HOME'])\n"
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
            self.assertEqual(attempt["blocked_paths"], [str(self.blocked)])
            self.assertEqual(attempt["environment_overrides"]["XDG_STATE_HOME"], state)
        self.assertEqual(result["attempts"][1]["resumed_from_session_id"], "ses_restricted")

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
