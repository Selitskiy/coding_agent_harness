import json
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.validation import (ValidationSpec, describe_validation, resolve_validation,
                                      run_validation, validation_protected_paths)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / "configs"
        self.base.mkdir()
        self.project = self.root / "project"
        self.project.mkdir()
        self.attempt = self.root / "run"

    def script(self, code, *, env=None, cwd=None, timeout=5):
        path = self.root / "validate.py"
        path.write_text(code, encoding="utf-8")
        return ValidationSpec([sys.executable, str(path)], cwd or self.project, env or {}, timeout)

    def test_resolves_explicit_paths_and_scalar_environment_without_creating_future_cwd(self):
        script = self.root / "validator.py"
        config = self.root / "settings.json"
        config.write_text("{}")
        with patch.dict(os.environ, {"VALIDATOR_SCRIPT": str(script)}):
            spec = resolve_validation({"validation": {
                "command": ["python3", "$VALIDATOR_SCRIPT", "--config=../settings.json", "", "relative-name"],
                "cwd": "../future", "env": {"COUNT": 3, "RATE": 0.5, "ENABLED": True},
            }}, self.base, self.project)
        self.assertEqual(spec.command, ["python3", str(script), f"--config={config}", "", "relative-name"])
        self.assertEqual(spec.cwd, self.root / "future")
        self.assertFalse(spec.cwd.exists())
        self.assertEqual(spec.timeout_seconds, 900)
        self.assertEqual(spec.env, {"COUNT": "3", "RATE": "0.5", "ENABLED": "True"})
        self.assertEqual(validation_protected_paths(spec), sorted([script, config]))
        self.assertIsNone(resolve_validation({}, self.base, self.project))

    def test_invalid_configurations_fail_without_writes_or_subprocesses(self):
        bad = [None, False, [], {}, {"command": "validator"}, {"command": []},
               {"command": [""]}, {"command": ["validator", 3]}, {"command": ["validator\0"]},
               {"command": ["validator"], "unknown": True},
               *({"command": ["validator"], "timeout_seconds": value} for value in (0, -1, True, 1.5, "5")),
               *({"command": ["validator"], "cwd": value} for value in (None, "", False, "bad\0")),
               *({"command": ["validator"], "env": value} for value in
                 (None, [], {"BAD=NAME": "x"}, {"": "x"}, {"1BAD": "x"}, {1: "x"},
                  {"VALUE": None}, {"VALUE": []}, {"VALUE": {}}, {"VALUE": "x\0"}))]
        before = set(self.root.rglob("*"))
        with patch("agent_harness.validation.subprocess.Popen") as launch:
            for value in bad:
                with self.subTest(validation=value), self.assertRaisesRegex(ValueError, "validation"):
                    resolve_validation({"validation": value}, self.base, self.project)
        launch.assert_not_called()
        self.assertEqual(set(self.root.rglob("*")), before)

    def test_default_cwd_and_protected_paths_exclude_directory_and_future_output_arguments(self):
        config = self.root / "validation.json"
        config.write_text("{}")
        future_script = self.root / "validate.sh"
        spec = resolve_validation({"validation": {
            "command": [sys.executable, str(future_script), f"--config={config}",
                        f"--project={self.project}", str(self.root / "future-output")],
        }}, self.base, self.project)
        self.assertEqual(spec.cwd, self.project)
        self.assertEqual(validation_protected_paths(spec),
                         sorted([Path(sys.executable).resolve(), future_script, config]))

    def test_describe_is_read_only_and_redacts_credentials_without_hiding_numeric_token_limits(self):
        spec = ValidationSpec(["validator", "--api-key", "argument-private-value"], self.project,
                              {"API_TOKEN": "environment-private-value", "MAX_OUTPUT_TOKENS": "65539"}, 5)
        before = set(self.root.rglob("*"))
        with patch("agent_harness.validation.subprocess.Popen") as launch:
            result = describe_validation(spec)
        launch.assert_not_called()
        self.assertEqual(result["status"], "planned")
        self.assertEqual(result["environment_overrides"], {"API_TOKEN": "<redacted>", "MAX_OUTPUT_TOKENS": "65539"})
        self.assertTrue(result["launch_redacted"])
        self.assertNotIn("argument-private-value", json.dumps(result))
        self.assertNotIn("environment-private-value", json.dumps(result))
        self.assertEqual(set(self.root.rglob("*")), before)

    def test_success_records_separate_logs_and_effective_environment(self):
        spec = self.script("""import json, os, sys
from pathlib import Path
assert sys.stdin.read() == ''
assert os.environ['VALIDATION_INHERITED'] == 'inherited'
assert os.environ['VALIDATION_OVERRIDE'] == 'configured'
assert os.environ['API_TOKEN'] == 'private-validator-value'
assert Path(os.environ['AGENT_HARNESS_VALIDATION_DIR']).name == 'validation'
print(json.dumps({'cwd': str(Path.cwd()), 'override': os.environ['VALIDATION_OVERRIDE']}))
print('diagnostic', file=sys.stderr)
""", env={"VALIDATION_OVERRIDE": "configured", "API_TOKEN": "private-validator-value"})
        with patch.dict(os.environ, {"VALIDATION_INHERITED": "inherited", "VALIDATION_OVERRIDE": "inherited"}):
            result = run_validation(spec, self.attempt)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(json.loads(Path(result["stdout_file"]).read_text()),
                         {"cwd": str(self.project), "override": "configured"})
        self.assertEqual(Path(result["stderr_file"]).read_text(), "diagnostic\n")
        self.assertNotIn("VALIDATION_INHERITED", result["environment_overrides"])
        self.assertEqual(result["environment_overrides"]["VALIDATION_OVERRIDE"], "configured")
        self.assertGreaterEqual(result["duration_seconds"], 0)
        metadata_path = self.attempt / "validation/metadata.json"
        self.assertEqual(json.loads(metadata_path.read_text()), result)
        self.assertNotIn("private-validator-value", metadata_path.read_text())
        self.assertFalse((self.attempt / "stdout.txt").exists())
        self.assertFalse((self.attempt / "stderr.txt").exists())

    def test_numerical_report_is_attached_and_previous_report_is_not_reused(self):
        spec = self.script('''import json, os
from pathlib import Path
path=Path(os.environ['AGENT_HARNESS_VALIDATION_DIR'])/'fastcalo-result.json'
path.write_text(json.dumps({'schema_version':1,'kind':'fastcalo_cell_energy','status':'passed','backends':{}}))
''', env={"AGENT_HARNESS_VALIDATION_DIR": str(self.root / "wrong")})
        first = run_validation(spec, self.attempt)
        self.assertEqual(first["numerical_validation"]["status"], "passed")
        self.assertEqual(first["environment_overrides"]["AGENT_HARNESS_VALIDATION_DIR"], str(self.attempt / "validation"))
        self.assertFalse((self.root / "wrong").exists())
        second = run_validation(self.script("raise SystemExit(1)"), self.attempt)
        self.assertEqual(second["status"], "failed")
        self.assertNotIn("numerical_validation", second)

    def test_nonzero_exit_is_failed_even_when_stdout_claims_completion(self):
        spec = self.script("import sys\nprint('All Tests Complete')\nprint('validation failed', file=sys.stderr)\nsys.exit(7)\n")
        result = run_validation(spec, self.attempt)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["exit_code"], 7)
        self.assertIn("All Tests Complete", Path(result["stdout_file"]).read_text())
        self.assertIn("validation failed", Path(result["stderr_file"]).read_text())

    def test_missing_executable_and_working_directory_are_durable_launch_errors(self):
        specs = [ValidationSpec([str(self.root / "missing-executable")], self.project, {}, 5),
                 self.script("raise AssertionError('must not run')", cwd=self.root / "missing-cwd")]
        for index, spec in enumerate(specs):
            with self.subTest(index=index):
                attempt = self.root / f"run-{index}"
                result = run_validation(spec, attempt)
                self.assertEqual(result["status"], "launch_error")
                self.assertIsNone(result["exit_code"])
                self.assertIn("FileNotFoundError", result["error"])
                self.assertTrue(Path(result["stdout_file"]).is_file())
                self.assertTrue(Path(result["stderr_file"]).is_file())
                self.assertEqual(json.loads((attempt / "validation/metadata.json").read_text()), result)

    @unittest.skipUnless(hasattr(os, "killpg") and Path("/proc").is_dir(), "requires POSIX process groups and procfs")
    def test_timeout_terminates_child_even_when_group_leader_exits_on_sigterm(self):
        pid_file = self.root / "child.pid"
        child_code = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
        spec = self.script(f"""import subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', {child_code!r}])
Path({str(pid_file)!r}).write_text(str(child.pid))
time.sleep(60)
""", timeout=1)
        result = run_validation(spec, self.attempt)
        self.assertEqual(result["status"], "timeout")
        self.assertLess(result["exit_code"], 0)
        self.assertIn("timed out", result["error"])
        pid = int(pid_file.read_text())
        proc_status = Path(f"/proc/{pid}/stat")
        deadline = time.monotonic() + 1
        while proc_status.exists() and time.monotonic() < deadline:
            if proc_status.read_text().split(") ", 1)[1].split()[0] == "Z":
                break
            time.sleep(0.01)
        if proc_status.exists():
            state = proc_status.read_text().split(") ", 1)[1].split()[0]
            if state != "Z":
                os.kill(pid, signal.SIGKILL)
            self.assertEqual(state, "Z", "validator child survived timeout cleanup")

    def test_interruption_stops_process_group_and_returns_persisted_status(self):
        class InterruptedProcess:
            pid = 12345
            returncode = None
            waits = 0

            def wait(self, timeout=None):
                self.waits += 1
                if self.waits == 1:
                    raise KeyboardInterrupt
                self.returncode = -signal.SIGTERM
                return self.returncode

        proc = InterruptedProcess()
        spec = ValidationSpec(["validator"], self.project, {}, 5)
        with patch("agent_harness.validation.subprocess.Popen", return_value=proc), \
             patch("agent_harness.validation.os.killpg") as kill:
            result = run_validation(spec, self.attempt)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["exit_code"], -signal.SIGTERM)
        self.assertEqual([call.args for call in kill.call_args_list],
                         [(proc.pid, signal.SIGTERM), (proc.pid, signal.SIGKILL)])
        self.assertEqual(json.loads((self.attempt / "validation/metadata.json").read_text()), result)


if __name__ == "__main__":
    unittest.main()
