import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.adapters import build_plan
from agent_harness.cli import main
from agent_harness.config import resolve_args
from agent_harness.runner import execute, make_run_dir


class HarnessTests(unittest.TestCase):
    def test_cli_direct_file_launch(self):
        cli = Path(__file__).resolve().parents[1] / "agent_harness" / "cli.py"
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run(
                [sys.executable, str(cli), "--help"],
                cwd=cwd, capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--config", result.stdout)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        harness_file = patch("agent_harness.runner.__file__", str(self.root / "agent_harness/runner.py"))
        harness_file.start()
        self.addCleanup(harness_file.stop)
        self.project = self.root / "repo"
        self.project.mkdir()
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("Hello agent!\nLook at the source code.\n", encoding="utf8")
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()

    def test_claude_mapping_and_unsupported(self):
        agent = {"kind": "claude", "command": "claude-brain", "default_model": "GLM-5.3-Flash",
                 "args": ["--allowedTools", "Bash", "--permission-mode", "acceptEdits"], "debug": True}
        plan = build_plan(agent, {"reasoning_effort": "max", "temperature": 0.7,
                                  "context_window": 128000}, self.prompt, self.run_dir)
        self.assertEqual(plan.argv[:3], ["claude-brain", "-p", "--output-format"])
        self.assertIn("--effort", plan.argv)
        self.assertIn("max", plan.argv)
        self.assertTrue(plan.stdin_prompt)
        self.assertEqual(plan.env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "128000")
        self.assertIn("temperature", plan.unsupported)
        self.assertIn(str(self.run_dir / "claude-debug.log"), plan.argv)

    def test_codex_mapping(self):
        agent = {"kind": "codex", "command": ["codex"], "default_model": "gpt-6",
                 "args": ["--sandbox", "read-only"]}
        p = build_plan(agent, {"reasoning_effort": "high", "auto_compact_tokens": 96000,
                               "temperature": 0.7}, self.prompt, self.run_dir)
        self.assertEqual(p.argv[-1], "-")
        self.assertIn('model_reasoning_effort="high"', p.argv)
        self.assertIn("model_auto_compact_token_limit=96000", p.argv)
        self.assertIn("temperature", p.unsupported)

    def test_opencode_inline_configuration(self):
        agent = {"kind": "opencode", "command": "opencode", "default_model": "brain/gemma-4-26b",
                 "opencode_agent": "opencode-default"}
        p = build_plan(agent, {"reasoning_effort": "high", "temperature": 0.7,
                               "top_p": 0.9, "context_window": 32768,
                               "compaction_reserved": 12288,
                               "provider_options": {"topK": 42}}, self.prompt, self.run_dir)
        inline = json.loads(p.env["OPENCODE_CONFIG_CONTENT"])
        opts = inline["agent"]["opencode-default"]
        self.assertEqual(opts["temperature"], 0.7)
        self.assertEqual(opts["top_p"], 0.9)
        self.assertEqual(opts["reasoningEffort"], "high")
        self.assertEqual(opts["topK"], 42)
        self.assertEqual(inline["provider"]["brain"]["models"]["gemma-4-26b"]["limit"]["context"], 32768)
        self.assertEqual(inline["compaction"]["reserved"], 12288)
        self.assertEqual(p.argv[-1], self.prompt.read_text(encoding="utf8"))
        self.assertFalse(p.stdin_prompt)

    def test_generic_flag_routing(self):
        agent = {"kind": "generic", "command": "fake-agent --batch",
                 "parameter_flags": {"temperature": "--temp", "reasoning_effort": "--thinking"},
                 "parameter_env": {"top_p": "SAMPLING_TOP_P"}}
        p = build_plan(agent, {"temperature": 0.4, "reasoning_effort": "medium", "top_p": 0.9},
                       self.prompt, self.run_dir)
        self.assertEqual(p.argv, ["fake-agent", "--batch", "--temp", "0.4", "--thinking", "medium"])
        self.assertEqual(p.env["SAMPLING_TOP_P"], "0.9")
        self.assertFalse(p.unsupported)

    def test_opencode_config_keeps_explicit_model_and_inference_precedence(self):
        configured = {
            "websearch": {"provider": "random"},
            "permissions": [{"action": "websearch", "resource": "*", "effect": "allow"}],
            "agent": {"build": {"model": "other/model", "temperature": 0.1}},
            "provider": {"brain": {"models": {"test": {"limit": {"context": 100, "output": 200}}}}},
        }
        original = json.dumps(configured, sort_keys=True)
        plan = build_plan({"kind": "opencode", "default_model": "brain/test", "opencode_config": configured},
                          {"temperature": 0.7, "context_window": 500}, self.prompt, self.run_dir)
        inline = json.loads(plan.env["OPENCODE_CONFIG_CONTENT"])

        self.assertEqual(inline["websearch"], {"provider": "random"})
        self.assertEqual(inline["permissions"], configured["permissions"])
        self.assertEqual(inline["agent"]["build"]["model"], "brain/test")
        self.assertEqual(inline["agent"]["build"]["temperature"], 0.7)
        self.assertEqual(inline["provider"]["brain"]["models"]["test"]["limit"], {"context": 500, "output": 200})
        self.assertEqual(json.dumps(configured, sort_keys=True), original)

    def test_opencode_config_must_be_an_object(self):
        for value in (None, [], "invalid", False):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "opencode_config must be an object"):
                build_plan({"kind": "opencode", "opencode_config": value}, {}, self.prompt, self.run_dir)

    def test_config_argument_paths(self):
        args = ["--settings", "$HOME/.claude/settings.brain.json",
                "--settings=./settings.json", "../shared/settings.json",
                "~/.claude/settings.json", "--allowedTools", "Bash",
                "--permission-mode", "acceptEdits", "provider/model"]
        with patch.dict(os.environ, {"HOME": str(self.root)}):
            resolved = resolve_args(args, self.project)
        self.assertEqual(resolved[:5], [
            "--settings", str(self.root / ".claude/settings.brain.json"),
            "--settings=" + str(self.project / "settings.json"),
            str(self.root / "shared/settings.json"),
            str(self.root / ".claude/settings.json"),
        ])
        self.assertEqual(resolved[5:], args[5:])

    def test_argument_paths_resolved_in_dry_run(self):
        config = self._config("claude", kind="claude")
        config["agents"]["test"]["args"] = ["--settings", "./settings.json"]
        config_dir = self.root / "configs"
        config_dir.mkdir()
        config["experiments"][0]["prompt_file"] = str(self.prompt)
        config["experiments"][0]["cwd"] = str(self.project)
        with patch("agent_harness.runner.__file__", str(self.root / "agent_harness/runner.py")):
            result = execute(config, config["experiments"][0], config_dir, dry_run=True)
        self.assertIn(str(self.root / "settings.json"), result["argv_redacted"])
        self.assertEqual(config["agents"]["test"]["args"][1], "./settings.json")

    def test_reject_unknown_inference_key(self):
        with self.assertRaisesRegex(ValueError, "Unknown inference keys"):
            build_plan({"kind": "claude"}, {"typo_topp": 0.9}, self.prompt, self.run_dir)

    def _config(self, command, kind="generic", *, inference=None, policy="warn", prompt_transport="stdin"):
        return {
            "defaults": {"results_dir": str(self.root / "results"), "unsupported_policy": policy, "timeout_seconds": 5},
            "agents": {"test": {"kind": kind, "command": command,
                                 "prompt_transport": prompt_transport, "format": "json",
                                 "inference": inference or {}}},
            "experiments": [{"name": "smoke", "agent": "test", "prompt_file": "prompt.txt", "cwd": "repo"}],
        }

    def test_results_relative_to_harness_directory(self):
        config_dir = self.root / "configs"
        config_dir.mkdir()
        for defaults in ({}, {"results_dir": "custom-results"}):
            with self.subTest(defaults=defaults), patch(
                "agent_harness.runner.__file__", str(self.root / "agent_harness" / "runner.py")
            ), patch("agent_harness.runner.Path.cwd", return_value=config_dir):
                run_dir = make_run_dir({"defaults": defaults}, config_dir, "smoke")
            expected = self.root / defaults.get("results_dir", "results")
            self.assertEqual(run_dir.parent, expected)
            self.assertTrue(run_dir.is_dir())
        self.assertFalse((config_dir / "results").exists())

    def test_end_to_end_with_mock_cli(self):
        script = self.root / "mock_cli.py"
        script.write_text('''#!/usr/bin/env python3
import json, os, sys
prompt = sys.stdin.read()
print(json.dumps({"result": prompt.strip(), "session_id": "mock-session", "is_error": False}))
print("secret from stderr", file=sys.stderr)
''')
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        config = self._config([str(script)])
        res = execute(config, config["experiments"][0], self.root)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["exit_code"], 0)
        self.assertIn("Hello agent!", res["parsed_output"]["result"])
        self.assertEqual(res["parsed_output"]["session_id"], "mock-session")
        self.assertTrue(Path(res["run_dir"], "stderr.txt").exists())
        self.assertTrue(Path(res["run_dir"], "metadata.json").exists())

    def test_cli_cwd_override_starts_agent_in_selected_directory(self):
        project = self.root / "selected project"
        project.mkdir()
        config = self._config([
            sys.executable, "-c",
            "import json, os; print(json.dumps(dict(result=os.getcwd())))",
        ])
        config_path = self.root / "experiments.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with patch("sys.stdout"):
            status = main(["--config", str(config_path), "--cwd", project.name])
        self.assertEqual(status, 0)
        metadata_path = next((self.root / "results").glob("*/metadata.json"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["cwd"], str(project))
        self.assertEqual(metadata["parsed_output"]["result"], str(project))

    def test_codex_mock_integration_and_session(self):
        script = self.root / "codex_mock.py"
        script.write_text('#!/usr/bin/env python3\nimport json, sys\nif sys.argv[-1] != "-":\n    raise SystemExit(7)\nassert "Hello agent!" in sys.stdin.read()\nprint(json.dumps({"type": "thread.started", "thread_id": "thread-abc"}))\nprint(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "codex-analysis"}}))\n')
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        config = self._config([str(script)], "codex", inference={"reasoning_effort": "high"})
        res = execute(config, config["experiments"][0], self.root)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["parsed_output"]["session_id"], "thread-abc")
        self.assertIn("codex-analysis", res["parsed_output"]["final_text"])

    def test_opencode_mock_integration_and_runtime_config(self):
        script = self.root / "opencode_mock.py"
        script.write_text('#!/usr/bin/env python3\nimport json, os, sys\nassert sys.argv[1] == "run"\nassert "Hello agent!" in sys.argv[-1]\ninline = json.loads(os.environ["OPENCODE_CONFIG_CONTENT"])\nassert inline["agent"]["build"]["temperature"] == 0.7\nprint(json.dumps({"type": "text", "sessionID": "ses-abc", "part": {"text": "gemma-analysis"}}))\n')
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        config = self._config([str(script)], "opencode", inference={"temperature": 0.7})
        config["agents"]["test"]["default_model"] = "brain/gemma-4-26b"
        res = execute(config, config["experiments"][0], self.root)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["parsed_output"]["session_id"], "ses-abc")
        self.assertEqual(res["parsed_output"]["final_text"], "gemma-analysis")

    def test_dry_run_does_not_require_credentials_or_create_results(self):
        config = self._config(["fake"])
        config["agents"]["test"]["requires_env"] = ["SOME_NONEXISTENT_AGENT_KEY_1234"]
        res = execute(config, config["experiments"][0], self.root, dry_run=True)
        self.assertEqual(res["run_dir"], "<created at execution>")
        self.assertFalse((self.root / "results").exists())

    def test_continuation_prompts_and_early_stop(self):
        continuation = self.root / "continue.txt"
        continuation.write_text("Continue now", encoding="utf-8")
        for transport in ("stdin", "argument", "file"):
            with self.subTest(transport=transport):
                script = self.root / "continue_cli.py"
                script.write_text(
                    "import json, sys\nfrom pathlib import Path\n"
                    f"transport = {transport!r}\n"
                    "prompt = sys.stdin.read() if transport == 'stdin' else "
                    "(Path(sys.argv[1]).read_text() if transport == 'file' else sys.argv[1])\n"
                    "print(json.dumps(dict(result='TASK_COMPLETED' if prompt == 'Continue now' else 'unfinished')))\n"
                )
                config = self._config([sys.executable, str(script)], prompt_transport=transport)
                exp = config["experiments"][0]
                exp.update(continue_prompt_file="continue.txt", successful_marker="TASK_COMPLETED", max_continue_loops=3)
                result = execute(config, exp, self.root)
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["continue_loops"], 1)
                self.assertTrue(result["successful_marker_found"])
                self.assertEqual(len(result["attempts"]), 2)
                self.assertEqual(result["attempts"][0]["prompt_file"], str(self.prompt))
                self.assertEqual(result["attempts"][1]["prompt_file"], str(continuation))
                self.assertTrue(Path(result["run_dir"], "continue-1", "stdout.txt").exists())

    def test_continuation_limit_and_initial_success(self):
        for output, exit_code, expected_attempts, status in (
            ("unfinished", 1, 1, "nonzero_exit"),
            ("DONE", 0, 1, "completed"),
            ("unfinished", 0, 3, "marker_not_found"),
            ("DONE", 1, 1, "nonzero_exit"),
        ):
            with self.subTest(output=output):
                config = self._config([sys.executable, "-c",
                                       f"import json,sys; print(json.dumps(dict(result={output!r}))); sys.exit({exit_code})"])
                exp = config["experiments"][0]
                exp.update(continue_prompt_file="prompt.txt", successful_marker="DONE", max_continue_loops=2)
                result = execute(config, exp, self.root)
                self.assertEqual(len(result["attempts"]), expected_attempts)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["continue_loops"], expected_attempts - 1)
                self.assertEqual(result["successful_marker_found"], output == "DONE")
                self.assertEqual(Path(result["run_dir"], "continue-1").exists(), expected_attempts > 1)

    def test_continuation_validation(self):
        config = self._config(["fake"])
        for settings in ({"max_continue_loops": -1}, {"max_continue_loops": True},
                         {"max_continue_loops": 1}, {"successful_marker": ""},
                         {"continue_prompt_file": "missing.txt"}):
            with self.subTest(settings=settings), self.assertRaises((ValueError, FileNotFoundError)):
                execute(config, dict(config["experiments"][0], **settings), self.root, dry_run=True)

    def test_prompt_paths_relative_to_harness_root(self):
        config_dir = self.root / "configs"
        config_dir.mkdir()
        prompts = config_dir / "prompts"
        prompts.mkdir()
        initial = prompts / "task.txt"
        initial.write_text("Initial task", encoding="utf-8")
        continuation = prompts / "continue.txt"
        continuation.write_text("Continue task", encoding="utf-8")
        config = self._config(["fake"])
        exp = config["experiments"][0]
        exp.update(cwd=str(self.project), prompt_file="./configs/prompts/task.txt",
                   continue_prompt_file="./configs/prompts/continue.txt",
                   successful_marker="DONE", max_continue_loops=1)
        result = execute(config, exp, config_dir, dry_run=True)
        self.assertEqual(result["prompt_file"], str(initial))
        self.assertEqual(result["continue_prompt_file"], str(continuation))

    def test_unsupported_policy_error(self):
        config = self._config("claude", "claude", inference={"temperature": 0.5}, policy="error")
        with self.assertRaisesRegex(ValueError, "Unsupported settings"):
            execute(config, config["experiments"][0], self.root, dry_run=True)

    def test_argument_prompt_not_duplicated_in_metadata(self):
        config = self._config("fake", "generic", prompt_transport="argument")
        res = execute(config, config["experiments"][0], self.root, dry_run=True)
        self.assertNotIn("Hello agent!", json.dumps(res))
        self.assertIn("<prompt content from prompt.txt>", res["argv_redacted"])


if __name__ == "__main__":
    unittest.main()
