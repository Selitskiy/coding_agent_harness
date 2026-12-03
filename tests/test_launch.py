import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.runner import execute
from agent_harness.launch import describe_launch, redact_configuration


class LaunchTests(unittest.TestCase):
    def test_codex_token_limit_is_visible_while_credentials_are_redacted(self):
        argv = ["codex", "exec", "-c", "model_auto_compact_token_limit=400000",
                "-c", "api_token=private-api-token", "-c", "access_token=private-access-token",
                "-c", "model_auto_compact_token_limit_secret=private-limit-secret",
                "-H", "Authorization: Bearer private-auth", "-"]
        result = describe_launch(argv, Path("/workspace"), Path("/prompt.txt"),
                                 stdin_prompt=True, prompt_arg_index=None,
                                 environment={}, overrides={}, unset=[])
        self.assertIn("model_auto_compact_token_limit=400000", result["launch_command"])
        self.assertIn("model_auto_compact_token_limit=400000", result["argv_redacted"])
        for secret in ("private-api-token", "private-access-token", "private-limit-secret", "private-auth"):
            self.assertNotIn(secret, json.dumps(result))
        self.assertEqual(redact_configuration({"model_auto_compact_token_limit": "400000",
                                              "access_token": "private-access-token"}, {}),
                         {"model_auto_compact_token_limit": "400000", "access_token": "<redacted>"})

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="harness-launch-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project = self.root / "workspace 'quoted' $(printf unused)"
        self.project.mkdir()
        self.prompt = self.root / "prompt 'quoted'.txt"
        self.prompt.write_text("Private prompt\n", encoding="utf-8")
        self.script = self.root / "backend 'quoted'.py"
        self.script.write_text(
            "import json, os, sys\n"
            "names = ['HARNESS_TEST_VALUE', 'HARNESS_TEST_SAME', 'HARNESS_TEST_INHERITED', "
            "'CLAUDE_CODE_EFFORT_LEVEL', 'CLAUDE_CODE_DISABLE_AUTO_MEMORY', "
            "'CLAUDE_CODE_MAX_OUTPUT_TOKENS', 'OPENCODE_CONFIG_CONTENT']\n"
            "payload = dict(cwd=os.getcwd(), argv=sys.argv[1:], "
            "environment={name: os.environ.get(name) for name in names}, "
            "stdin=sys.stdin.buffer.read().decode('utf-8'))\n"
            "print(json.dumps(dict(type='result', result=payload)))\n",
            encoding="utf-8",
        )

    def config(self, *, kind="generic", transport="stdin", arguments=()):
        return {
            "defaults": {"cwd": str(self.project), "results_dir": str(self.root / "results"),
                         "timeout_seconds": 5},
            "agents": {"test": {"kind": kind, "command": [sys.executable, str(self.script), *arguments],
                                 "prompt_transport": transport, "format": "json"}},
            "experiments": [{"name": "launch", "agent": "test", "prompt_file": str(self.prompt)}],
        }

    def run_task(self, config, **kwargs):
        return execute(config, config["experiments"][0], self.root, **kwargs)

    def replay(self, result):
        replayed = subprocess.run(result["launch_command"], shell=True, executable="/bin/bash",
                                  capture_output=True, text=True, timeout=5)
        self.assertEqual(replayed.returncode, 0, replayed.stderr)
        return json.loads(replayed.stdout)["result"]

    def saved_metadata(self, result):
        return json.loads(Path(result["run_dir"], "metadata.json").read_text(encoding="utf-8"))

    def test_stdin_command_replays_quoted_arguments_environment_and_raw_prompt(self):
        unexpected = self.root / "unexpected"
        value = f"quotes ' \" $HOME $(touch {unexpected})\nsecond line"
        arguments = ["argument with spaces", "'single' and \"double\"", "$(printf injected)", "", "line\nbreak"]
        raw_prompt = b"Private stdin $HOME $(printf ignored)\r\nlast line\r\n\r\n"
        self.prompt.write_bytes(raw_prompt)
        config = self.config(arguments=arguments)
        config["experiments"][0]["env"] = {"HARNESS_TEST_VALUE": value, "HARNESS_TEST_SAME": "same"}
        with patch.dict(os.environ, {"HARNESS_TEST_INHERITED": "inherited", "HARNESS_TEST_SAME": "same"}):
            result = self.run_task(config)
            self.assertEqual(result["status"], "completed")
            actual = result["parsed_output"]["result"]
            self.assertEqual(self.replay(result), actual)
        self.assertEqual(actual["cwd"], str(self.project))
        self.assertEqual(actual["argv"], arguments)
        self.assertEqual(actual["stdin"], raw_prompt.decode("utf-8"))
        self.assertEqual(result["environment_overrides"],
                         {"HARNESS_TEST_VALUE": value, "HARNESS_TEST_SAME": "same"})
        self.assertNotIn("HARNESS_TEST_INHERITED", result["environment_overrides"])
        self.assertEqual(result["environment_unset"], [])
        self.assertFalse(result["launch_redacted"])
        self.assertNotIn(raw_prompt.decode("utf-8"), result["launch_command"])
        self.assertFalse(unexpected.exists())
        saved = self.saved_metadata(result)
        for field in ("launch_command", "environment_overrides", "environment_unset", "launch_redacted"):
            self.assertEqual(saved[field], result[field])

    def test_argument_command_replays_normalized_prompt_with_trailing_newlines(self):
        self.prompt.write_bytes(b"Private argument 'quotes' $(printf ignored)\r\nlast\r\n\r\n")
        config = self.config(transport="argument", arguments=["prefix"])
        result = self.run_task(config)
        self.assertEqual(result["status"], "completed")
        actual = result["parsed_output"]["result"]
        self.assertEqual(actual["argv"], ["prefix", self.prompt.read_text(encoding="utf-8")])
        self.assertEqual(actual["stdin"], "")
        self.assertEqual(self.replay(result), actual)
        self.assertNotIn("Private argument", result["launch_command"])
        self.assertNotIn("Private argument", json.dumps(result["argv_redacted"]))
        self.assertFalse(result["launch_redacted"])

    def test_file_and_none_commands_replay_without_inheriting_shell_stdin(self):
        for transport in ("file", "none"):
            with self.subTest(transport=transport):
                result = self.run_task(self.config(transport=transport, arguments=["prefix"]))
                self.assertEqual(result["status"], "completed")
                actual = result["parsed_output"]["result"]
                self.assertEqual(actual["argv"], ["prefix", str(self.prompt)] if transport == "file" else ["prefix"])
                self.assertEqual(actual["stdin"], "")
                self.assertEqual(self.replay(result), actual)

    def test_dry_run_describes_launch_without_results_or_temporary_paths(self):
        config = self.config(arguments=["{run_dir}"])
        config["defaults"]["env"] = {"HARNESS_TEST_VALUE": "configured"}
        result = self.run_task(config, dry_run=True)
        self.assertEqual(result["environment_overrides"], {"HARNESS_TEST_VALUE": "configured"})
        self.assertEqual(result["environment_unset"], [])
        self.assertFalse(result["launch_redacted"])
        self.assertIn("<run_dir>", result["launch_command"])
        self.assertNotIn("agent-harness-plan-", json.dumps(result))
        self.assertFalse((self.root / "results").exists())

    def test_claude_effective_environment_unset_and_session_match_replay(self):
        config = self.config(kind="claude")
        config["defaults"]["env"] = {"HOME": str(self.root), "HARNESS_TEST_VALUE": "defaults",
                                      "CLAUDE_CODE_EFFORT_LEVEL": "configured",
                                      "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "0",
                                      "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "7"}
        config["agents"]["test"].update(env={"HARNESS_TEST_VALUE": "profile"},
                                         inference={"reasoning_effort": "high", "max_output_tokens": 1024})
        config["experiments"][0]["env"] = {"HARNESS_TEST_VALUE": "experiment"}
        with patch.dict(os.environ, {"HARNESS_TEST_VALUE": "inherited", "CLAUDE_CODE_EFFORT_LEVEL": "inherited"}):
            result = self.run_task(config)
            self.assertEqual(result["status"], "completed")
            actual = result["parsed_output"]["result"]
            self.assertEqual(self.replay(result), actual)
        environment = actual["environment"]
        self.assertEqual(environment["HARNESS_TEST_VALUE"], "experiment")
        self.assertIsNone(environment["CLAUDE_CODE_EFFORT_LEVEL"])
        self.assertEqual(environment["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1")
        self.assertEqual(environment["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "1024")
        self.assertEqual(result["environment_unset"], ["CLAUDE_CODE_EFFORT_LEVEL"])
        self.assertNotIn("CLAUDE_CODE_EFFORT_LEVEL", result["environment_overrides"])
        self.assertEqual(result["environment_overrides"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "1024")
        self.assertNotIn("__UNSET_CLAUDE_CODE_EFFORT_LEVEL__", result["launch_command"])
        self.assertIn(result["session_id_hint"], result["launch_command"])
        self.assertIn(result["session_id_hint"], actual["argv"])

    def test_opencode_command_contains_merged_configured_and_adapter_environment(self):
        config = self.config(kind="opencode")
        config["agents"]["test"].update(default_model="provider/selected", inference={"temperature": 0.7})
        configured = {"agent": {"build": {"temperature": 0.1, "keep": "configured"}}, "custom": True}
        config["experiments"][0]["env"] = {"OPENCODE_CONFIG_CONTENT": json.dumps(configured)}
        with patch.dict(os.environ, {"OPENCODE_CONFIG_CONTENT": '{"discarded_inherited":true}'}):
            result = self.run_task(config)
            self.assertEqual(result["status"], "completed")
            actual = result["parsed_output"]["result"]
            self.assertEqual(self.replay(result), actual)
        merged = json.loads(actual["environment"]["OPENCODE_CONFIG_CONTENT"])
        self.assertEqual(merged, {"agent": {"build": {"temperature": 0.7, "keep": "configured",
                                                       "model": "provider/selected"}}, "custom": True})
        self.assertEqual(json.loads(result["environment_overrides"]["OPENCODE_CONFIG_CONTENT"]), merged)

    def test_opencode_unattended_search_reaches_process_and_saved_launch(self):
        config = self.config(kind="opencode")
        settings = {
            "websearch": {"provider": "random"},
            "permissions": [
                {"action": "edit", "resource": "protected/*", "effect": "deny"},
                {"action": "websearch", "resource": "*", "effect": "allow"},
            ],
        }
        config["agents"]["test"]["opencode_config"] = settings
        inherited = {"websearch": {"provider": "tavily"}, "agent": {"build": {"temperature": 0.1}}}
        config["experiments"][0]["env"] = {"OPENCODE_CONFIG_CONTENT": json.dumps(inherited)}
        original = json.dumps(config, sort_keys=True)

        result = self.run_task(config)

        self.assertEqual(result["status"], "completed")
        actual = result["parsed_output"]["result"]
        effective = json.loads(actual["environment"]["OPENCODE_CONFIG_CONTENT"])
        self.assertEqual(effective["websearch"], settings["websearch"])
        self.assertEqual(effective["permissions"], settings["permissions"])
        self.assertEqual(effective["agent"]["build"]["temperature"], 0.1)
        self.assertEqual(self.replay(result), actual)
        self.assertEqual(json.loads(result["environment_overrides"]["OPENCODE_CONFIG_CONTENT"]), effective)
        self.assertEqual(self.saved_metadata(result)["agent_parameters"]["opencode_config"], settings)
        self.assertEqual(json.dumps(config, sort_keys=True), original)

    def test_credentials_are_used_for_launch_and_redacted_from_display_metadata(self):
        secrets = {"API_KEY": "private-api-key", "API_TOKEN": "private-api-token",
                   "PASSWORD": "private-password", "MY_SECRET": "private-secret"}
        nested_secret = "private-nested-key"
        configured = {**secrets, "CUSTOM_CONFIG": json.dumps({"nested": {"api_key": nested_secret,
                                                                       "max_tokens": 128}}),
                      "MAX_OUTPUT_TOKENS": "2048"}
        self.script.write_text(
            "import json, os\n"
            f"expected = {secrets!r}\n"
            "assert all(os.environ[name] == value for name, value in expected.items())\n"
            f"assert json.loads(os.environ['CUSTOM_CONFIG'])['nested']['api_key'] == {nested_secret!r}\n"
            "print(json.dumps(dict(result='credentials received')))\n",
            encoding="utf-8",
        )
        config = self.config()
        config["experiments"][0]["env"] = configured
        result = self.run_task(config)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["launch_redacted"])
        for name in secrets:
            self.assertEqual(result["environment_overrides"][name], "<redacted>")
        nested = json.loads(result["environment_overrides"]["CUSTOM_CONFIG"])
        self.assertEqual(nested, {"nested": {"api_key": "<redacted>", "max_tokens": 128}})
        self.assertEqual(result["environment_overrides"]["MAX_OUTPUT_TOKENS"], "2048")
        for display in (result, self.saved_metadata(result)):
            serialized = json.dumps(display)
            for secret in [*secrets.values(), nested_secret]:
                self.assertNotIn(secret, serialized)

    def test_missing_executable_still_persists_launch_details(self):
        config = self.config()
        missing = self.root / "missing executable"
        config["agents"]["test"]["command"] = [str(missing)]
        config["experiments"][0]["env"] = {"HARNESS_TEST_VALUE": "configured"}
        result = self.run_task(config)
        self.assertEqual(result["status"], "launch_error")
        self.assertIn(str(missing), result["launch_command"])
        self.assertEqual(result["environment_overrides"], {"HARNESS_TEST_VALUE": "configured"})
        self.assertEqual(self.saved_metadata(result)["launch_command"], result["launch_command"])

    def test_credentials_in_inline_and_separate_flags_are_redacted(self):
        inline_secret = "private-inline-credential"
        separate_secret = "private-separate-credential"
        self.script.write_text(
            "import json, sys\n"
            f"assert sys.argv[1:] == ['--api-key={inline_secret}', '--password', {separate_secret!r}]\n"
            "print(json.dumps(dict(result='credentials received')))\n",
            encoding="utf-8",
        )
        config = self.config(arguments=[f"--api-key={inline_secret}"])
        config["agents"]["test"]["args"] = ["--password", separate_secret]
        result = self.run_task(config)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["launch_redacted"])
        self.assertIn("--api-key=<redacted>", result["argv_redacted"])
        self.assertEqual(result["argv_redacted"][-2:], ["--password", "<redacted>"])
        for display in (result, self.saved_metadata(result)):
            serialized = json.dumps(display)
            self.assertNotIn(inline_secret, serialized)
            self.assertNotIn(separate_secret, serialized)

    def test_continuation_attempts_record_their_own_replayable_prompts(self):
        self.prompt.write_text("initial\n", encoding="utf-8")
        continuation = self.root / "continue prompt.txt"
        continuation.write_text("continue\n", encoding="utf-8")
        self.script.write_text(
            "import json, sys\n"
            "prompt = sys.stdin.read()\n"
            "print(json.dumps(dict(result='DONE' if prompt == 'continue\\n' else 'unfinished')))\n",
            encoding="utf-8",
        )
        config = self.config()
        config["experiments"][0].update(continue_prompt_file=str(continuation), successful_marker="DONE",
                                         max_continue_loops=1)
        result = self.run_task(config)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["attempts"]), 2)
        for attempt, prompt, expected in zip(result["attempts"], (self.prompt, continuation), ("unfinished", "DONE")):
            self.assertIn(shlex.quote(str(prompt)), attempt["launch_command"])
            self.assertEqual(self.replay(attempt), expected)
        self.assertEqual(result["launch_command"], result["attempts"][-1]["launch_command"])


if __name__ == "__main__":
    unittest.main()
