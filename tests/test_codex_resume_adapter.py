import copy
import unittest
from pathlib import Path

from agent_harness.adapters import build_plan


class CodexResumeAdapterTests(unittest.TestCase):
    def setUp(self):
        self.session = "019b85c1-38e2-7a20-a71c-8d7df2e27601"
        self.prompt = Path("/unused/continuation.txt")
        self.run_dir = Path("/unused/continue-1")
        self.agent = {
            "kind": "codex", "command": ["codex"], "default_model": "ripple-65b-preview",
            "ephemeral": False,
            "args": ["--sandbox", "workspace-write"],
            "codex_config": {"approval_policy": "never", "model_provider": "brain"},
        }
        self.inference = {"reasoning_effort": "max", "context_window": 516000,
                          "auto_compact_tokens": 400000, "text_verbosity": "low"}

    def plan(self, agent=None, inference=None):
        return build_plan(self.agent if agent is None else agent,
                          self.inference if inference is None else inference,
                          self.prompt, self.run_dir)

    def test_fresh_session_uses_selected_profile_and_preserves_settings(self):
        original = copy.deepcopy(self.agent)
        plan = self.plan()
        self.assertEqual(plan.argv[:3], ["codex", "exec", "--json"])
        self.assertEqual(plan.argv[-3:], ["--sandbox", "workspace-write", "-"])
        self.assertEqual(plan.argv.count("--profile"), 1)
        self.assertEqual(plan.argv[plan.argv.index("--profile") + 1], "ripple-65b-preview")
        self.assertNotIn("--model", plan.argv)
        self.assertNotIn("resume", plan.argv)
        self.assertIsNone(plan.session_id)
        self.assertTrue(plan.stdin_prompt)
        self.assertEqual(plan.format, "jsonl")
        self.assertFalse(plan.unsupported)
        self.assertEqual(self.agent, original)

    def test_resume_targets_exact_thread_after_parent_options_and_retains_current_overrides_once(self):
        agent = {**self.agent, "_resume_session_id": self.session}
        original = copy.deepcopy(agent)
        fresh = self.plan()
        plan = self.plan(agent)
        self.assertEqual(plan.argv, fresh.argv[:-1] + ["resume", self.session, "-"])
        self.assertEqual(plan.argv.count("resume"), 1)
        self.assertEqual(plan.argv.count(self.session), 1)
        resume_index = plan.argv.index("resume")
        self.assertLess(plan.argv.index("--sandbox"), resume_index)
        self.assertLess(plan.argv.index("--profile"), resume_index)
        self.assertEqual(plan.argv[plan.argv.index("--profile") + 1], "ripple-65b-preview")
        settings = [plan.argv[index + 1] for index, arg in enumerate(plan.argv[:-1]) if arg == "-c"]
        for setting in ('features.memories=false', 'model_reasoning_effort="max"',
                        'model_context_window=516000', 'model_auto_compact_token_limit=400000',
                        'model_verbosity="low"', 'approval_policy="never"', 'model_provider="brain"'):
            self.assertEqual(settings.count(setting), 1, setting)
        self.assertEqual(plan.session_id, self.session)
        self.assertTrue(plan.stdin_prompt)
        self.assertIsNone(plan.prompt_arg_index)
        self.assertEqual(plan.format, "jsonl")
        self.assertIn(self.session, " ".join(plan.notes))
        self.assertNotIn("--last", plan.argv)
        self.assertNotIn("--ephemeral", plan.argv)
        self.assertEqual(agent, original)

    def test_resume_requires_a_safe_explicit_session_id(self):
        for session in (None, False, 7, "", " ", "--last", "thread other", "thread\n", "../escape", "x" * 201):
            with self.subTest(session=session), self.assertRaisesRegex(ValueError, "explicit session ID"):
                self.plan({**self.agent, "_resume_session_id": session})

    def test_omitted_model_leaves_profile_selection_to_codex(self):
        agent = dict(self.agent)
        agent.pop("default_model")
        plan = self.plan(agent)
        self.assertNotIn("--profile", plan.argv)
        self.assertNotIn("--model", plan.argv)

    def test_auto_resume_rejects_conflicting_session_selection_in_args_or_command(self):
        settings = [
            {"args": ["resume", "other-thread"]},
            {"args": ["fork", "other-thread"]},
            {"args": ["--last"]},
            {"args": ["--last=true"]},
            {"args": ["--all"]},
            {"args": ["--session-id=other-thread"]},
            {"args": ["--thread-id", "other-thread"]},
            {"args": ["--resume", "other-thread"]},
            {"args": ["--continue"]},
            {"command": ["codex", "exec", "resume", "other-thread"]},
            {"command": "codex --last"},
        ]
        for setting in settings:
            with self.subTest(setting=setting), self.assertRaisesRegex(ValueError, "conflicts.*session selectors"):
                self.plan({**self.agent, **setting, "_resume_session_id": self.session})

    def test_auto_resume_rejects_ephemeral_sessions_in_setting_args_or_command(self):
        for setting in ({"ephemeral": True}, {"args": ["--ephemeral"]},
                        {"command": ["codex", "--ephemeral"]}):
            with self.subTest(setting=setting), self.assertRaisesRegex(ValueError, "persistent sessions"):
                self.plan({**self.agent, **setting, "_resume_session_id": self.session})

    def test_fresh_ephemeral_and_explicit_manual_selectors_keep_existing_behavior(self):
        ephemeral = self.plan({**self.agent, "ephemeral": True})
        self.assertIn("--ephemeral", ephemeral.argv)
        self.assertIsNone(ephemeral.session_id)
        manual = self.plan({**self.agent, "args": ["resume", "manual-thread"]})
        self.assertEqual(manual.argv[-3:], ["resume", "manual-thread", "-"])
        self.assertIsNone(manual.session_id)

    def test_resume_keeps_unmapped_inference_reporting_and_validates_args(self):
        plan = self.plan({**self.agent, "_resume_session_id": self.session}, {"temperature": 0.7})
        self.assertIn("temperature", plan.unsupported)
        for args in ("--sandbox workspace-write", ["--sandbox", 1]):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "list of strings"):
                self.plan({**self.agent, "_resume_session_id": self.session, "args": args})


if __name__ == "__main__":
    unittest.main()
