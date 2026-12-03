import copy
import json
import tempfile
import unittest
from pathlib import Path
from uuid import UUID

from agent_harness.adapters import build_plan


class OtherResumeAdapterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prompt = self.root / "continue.txt"
        self.prompt.write_text("Continue the previous work.\nKeep the previous context.\n\n", encoding="utf-8")
        self.run_dir = self.root / "run"
        self.claude_id = "019b85c1-38e2-7a20-a71c-8d7df2e27601"
        self.opencode_id = "ses_019b85c138e27a20a71c"
        self.claude = {
            "kind": "claude", "command": ["claude-brain"], "default_model": "gemma-4-26b",
            "args": ["--settings", str(self.root / "settings.json"), "--allowedTools", "Bash",
                     "--permission-mode", "acceptEdits"],
            "claude_settings": {"ultracode": True}, "debug": True,
        }
        self.claude_inference = {"reasoning_effort": "max", "context_window": 516000,
                                 "auto_compact_tokens": 400000, "max_output_tokens": 65539}
        self.opencode = {
            "kind": "opencode", "command": ["opencode"], "default_model": "brain/gemma-4-26b",
            "opencode_agent": "opencode-default", "variant": "high", "args": ["--print-logs"],
        }
        self.opencode_inference = {"reasoning_effort": "high", "temperature": 0.7, "top_p": 0.9,
                                   "context_window": 516000, "max_output_tokens": 65539,
                                   "compaction_reserved": 400000, "provider_options": {"topK": 42}}

    def plan(self, agent, inference=None):
        if inference is None:
            inference = self.claude_inference if agent["kind"] == "claude" else self.opencode_inference
        return build_plan(agent, inference, self.prompt, self.run_dir)

    def test_fresh_claude_generates_new_uuid_and_keeps_memory_disabled(self):
        original = copy.deepcopy(self.claude)
        first = self.plan(self.claude)
        second = self.plan(self.claude)
        self.assertEqual(str(UUID(first.session_id)), first.session_id)
        self.assertNotEqual(first.session_id, second.session_id)
        self.assertEqual(first.argv.count("--session-id"), 1)
        self.assertEqual(first.argv[first.argv.index("--session-id") + 1], first.session_id)
        self.assertNotIn("--resume", first.argv)
        self.assertEqual(first.env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1")
        self.assertTrue(first.stdin_prompt)
        self.assertEqual(first.format, "jsonl")
        self.assertEqual(self.claude, original)

    def test_claude_resume_uses_exact_uuid_without_creating_session_and_preserves_options(self):
        agent = {**self.claude, "_resume_session_id": self.claude_id}
        original = copy.deepcopy(agent)
        fresh = self.plan(self.claude)
        plan = self.plan(agent)
        self.assertEqual(plan.session_id, self.claude_id)
        self.assertEqual(plan.argv.count("--resume"), 1)
        self.assertEqual(plan.argv[plan.argv.index("--resume") + 1], self.claude_id)
        self.assertNotIn("--session-id", plan.argv)
        self.assertNotIn("--continue", plan.argv)
        self.assertNotIn("--fork-session", plan.argv)
        fresh_index = fresh.argv.index("--session-id")
        resume_index = plan.argv.index("--resume")
        self.assertEqual(fresh.argv[:fresh_index] + fresh.argv[fresh_index + 2:],
                         plan.argv[:resume_index] + plan.argv[resume_index + 2:])
        for option in ("--model", "--effort", "--debug-file", "--allowedTools", "--permission-mode"):
            self.assertEqual(plan.argv.count(option), 1, option)
        self.assertEqual(plan.env, fresh.env)
        self.assertEqual(plan.env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1")
        self.assertEqual(plan.argv[plan.argv.index("--model") + 1], "gemma-4-26b")
        self.assertTrue(plan.stdin_prompt)
        self.assertIsNone(plan.prompt_arg_index)
        self.assertFalse(plan.unsupported)
        self.assertIn(self.claude_id, " ".join(plan.notes))
        self.assertEqual(agent, original)

    def test_claude_auto_resume_rejects_non_uuid_ids(self):
        for session in ("not-a-uuid", "ses_abc", "019b85c138e27a20a71c8d7df2e27601"):
            with self.subTest(session=session), self.assertRaisesRegex(ValueError, "UUID"):
                self.plan({**self.claude, "_resume_session_id": session})

    def test_claude_auto_resume_rejects_conflicting_session_options_in_command_and_args(self):
        for selector in ("--resume", "-r", "--continue", "-c", "--session-id", "--fork-session"):
            for location in ("command", "args"):
                setting = ["claude", selector] if location == "command" else [selector + "=other"]
                with self.subTest(selector=selector, location=location), self.assertRaisesRegex(ValueError, "conflicts"):
                    self.plan({**self.claude, location: setting, "_resume_session_id": self.claude_id})

    def test_claude_auto_resume_requires_session_persistence(self):
        for setting in ({"args": ["--no-session-persistence"]},
                        {"command": "claude --no-session-persistence"}):
            with self.subTest(setting=setting), self.assertRaisesRegex(ValueError, "session persistence"):
                self.plan({**self.claude, **setting, "_resume_session_id": self.claude_id})

    def test_fresh_opencode_has_no_session_selector_and_keeps_argument_prompt(self):
        original = copy.deepcopy(self.opencode)
        plan = self.plan(self.opencode)
        self.assertIsNone(plan.session_id)
        self.assertNotIn("--session", plan.argv)
        self.assertNotIn("--continue", plan.argv)
        self.assertEqual(plan.prompt_arg_index, len(plan.argv) - 1)
        self.assertEqual(plan.argv[plan.prompt_arg_index], self.prompt.read_text(encoding="utf-8"))
        self.assertFalse(plan.stdin_prompt)
        self.assertEqual(plan.format, "jsonl")
        self.assertEqual(self.opencode, original)

    def test_opencode_resume_keeps_provider_model_variant_inline_options_and_prompt(self):
        agent = {**self.opencode, "_resume_session_id": self.opencode_id}
        original = copy.deepcopy(agent)
        fresh = self.plan(self.opencode)
        plan = self.plan(agent)
        self.assertEqual(plan.argv, fresh.argv[:-1] + ["--session", self.opencode_id, fresh.argv[-1]])
        self.assertEqual(plan.argv.count("--session"), 1)
        self.assertEqual(plan.argv.count(self.opencode_id), 1)
        self.assertNotIn("--continue", plan.argv)
        self.assertNotIn("--fork", plan.argv)
        for option in ("--model", "--agent", "--variant", "--print-logs"):
            self.assertEqual(plan.argv.count(option), 1, option)
        self.assertEqual(plan.env, fresh.env)
        inline = json.loads(plan.env["OPENCODE_CONFIG_CONTENT"])
        self.assertEqual(inline["agent"]["opencode-default"]["model"], "brain/gemma-4-26b")
        self.assertEqual(inline["agent"]["opencode-default"]["topK"], 42)
        self.assertEqual(plan.session_id, self.opencode_id)
        self.assertEqual(plan.prompt_arg_index, len(plan.argv) - 1)
        self.assertEqual(plan.argv[plan.prompt_arg_index], self.prompt.read_text(encoding="utf-8"))
        self.assertFalse(plan.stdin_prompt)
        self.assertFalse(plan.unsupported)
        self.assertIn(self.opencode_id, " ".join(plan.notes))
        self.assertEqual(agent, original)

    def test_opencode_auto_resume_rejects_latest_fork_and_explicit_session_options(self):
        for selector in ("--session", "-s", "--continue", "-c", "--fork"):
            for location in ("command", "args"):
                setting = ["opencode", selector] if location == "command" else [selector + "=other"]
                with self.subTest(selector=selector, location=location), self.assertRaisesRegex(ValueError, "conflicts"):
                    self.plan({**self.opencode, location: setting, "_resume_session_id": self.opencode_id})

    def test_auto_resume_validates_ids_and_args_for_both_adapters(self):
        for agent, session in ((self.claude, self.claude_id), (self.opencode, self.opencode_id)):
            for bad in (None, False, 4, "", " ", "--last", "thread other", "thread\n", "../escape", "x" * 201):
                with self.subTest(kind=agent["kind"], session=bad), self.assertRaisesRegex(ValueError, "session ID"):
                    self.plan({**agent, "_resume_session_id": bad})
            for args in ("--continue", ["--session", 3]):
                with self.subTest(kind=agent["kind"], args=args), self.assertRaisesRegex(ValueError, "list of strings"):
                    self.plan({**agent, "_resume_session_id": session, "args": args})

    def test_manual_session_flags_without_automatic_resume_keep_existing_behavior(self):
        claude = self.plan({**self.claude, "args": ["--session-id", self.claude_id]})
        self.assertEqual(claude.session_id, self.claude_id)
        self.assertEqual(claude.argv.count("--session-id"), 1)
        self.assertNotIn("--resume", claude.argv)
        opencode = self.plan({**self.opencode, "args": ["--session", self.opencode_id]})
        self.assertIsNone(opencode.session_id)
        self.assertEqual(opencode.argv.count("--session"), 1)


if __name__ == "__main__":
    unittest.main()
