import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.claude_usage import detect_version, usage_scope, usage_settings
from agent_harness.metrics import TOKEN_KEYS, aggregate_metrics, collect_metrics
from agent_harness.request_telemetry import RequestRecorder


class TokenCoverageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stdout = self.root / "stdout.jsonl"

    def collect(self, events, kind="claude", **kwargs):
        self.stdout.write_text("".join(json.dumps(event) + "\n" for event in events))
        return collect_metrics(kind, "jsonl", self.stdout, "completed", **kwargs)

    def models(self, fresh=10, output=3, read=20, write=5):
        return {"model": {"inputTokens": fresh, "outputTokens": output,
                          "cacheReadInputTokens": read, "cacheCreationInputTokens": write}}

    def final(self, models):
        return {"type": "result", "session_id": "root", "modelUsage": models}

    def test_missing_output_does_not_reject_verified_input(self):
        models = self.models(output=None)
        result = self.collect([self.final(models)], session_id="root", session_is_fresh=True)
        self.assertEqual(result["input_tokens"], 35)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertIsNone(result["output_tokens"])
        self.assertEqual(result["metric_sources"]["input_tokens"], "claude.modelUsage")

    def test_only_output_mismatch_does_not_downgrade_input(self):
        result = self.collect([
            {"type": "assistant", "message": {"id": "a", "usage": {"input_tokens": 10, "output_tokens": 1}}},
            {"type": "result", "usage": {"input_tokens": 10, "output_tokens": 7}},
        ])
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertEqual(result["coverage"]["output_tokens"], "partial")
        self.assertIn("output_tokens", result["coverage_reasons"])

    def test_whole_tree_snapshot_does_not_require_child_transcripts(self):
        result = self.collect([
            {"type": "assistant", "message": {"id": "a", "content": [{"type": "tool_use", "id": "child", "name": "Task"}]}},
            self.final(self.models()),
        ], session_id="root", session_is_fresh=True)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertEqual(result["coverage"]["llm_calls"], "partial")

    def test_damaged_child_log_does_not_invalidate_independent_root_snapshot(self):
        transcript = self.root / "telemetry" / "root.jsonl"
        child = transcript.with_suffix("") / "subagents" / "child.jsonl"
        child.parent.mkdir(parents=True)
        transcript.write_text("")
        child.write_text('{"truncated":')
        result = self.collect([self.final(self.models())], session_id="root", session_is_fresh=True,
                              transcript_path=transcript)
        self.assertEqual(result["input_tokens"], 35)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertTrue(any("Malformed" in note for note in result["notes"]))

    def test_later_unanswered_request_invalidates_final_snapshot(self):
        result = self.collect([self.final(self.models()), {"type": "api-request", "id": "late"}],
                              session_id="root", session_is_fresh=True)
        self.assertNotEqual(result["coverage"]["input_tokens"], "complete")
        self.assertNotIn("claude_usage_snapshot", result)

    def test_missing_response_usage_keeps_known_input_lower_bound(self):
        result = self.collect([
            {"type": "assistant", "message": {"id": "known", "usage": {"input_tokens": 100}}},
            {"type": "assistant", "message": {"id": "missing"}}, {"type": "result"},
        ])
        self.assertIsNone(result["input_tokens"])
        self.assertEqual(result["known_totals"]["input_tokens"], 100)
        self.assertEqual(result["coverage"]["input_tokens"], "partial")

    def baseline(self):
        return self.collect([self.final(self.models())], session_id="root", session_is_fresh=True,
                            claude_version="2.1.277")["claude_usage_snapshot"]

    def test_resume_delta_includes_auxiliary_calls_and_new_models(self):
        models = self.models(fresh=30, output=8, read=40, write=10)
        models["auxiliary"] = self.models(fresh=7, output=2, read=0, write=1)["model"]
        result = self.collect([self.final(models)], session_id="root", claude_version="2.1.277",
                              claude_usage_before=self.baseline())
        self.assertEqual(result["input_tokens"], 53)
        self.assertEqual(result["output_tokens"], 7)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertEqual(result["claude_token_usage_scope"], "session_cumulative_delta")

    def test_old_release_uses_invocation_totals_without_subtraction(self):
        result = self.collect([self.final(self.models())], session_id="root", claude_version="2.1.276",
                              claude_usage_before=self.baseline())
        self.assertEqual(result["input_tokens"], 35)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertNotIn("claude_usage_snapshot", result)

    def test_reset_or_missing_baseline_does_not_count_history(self):
        for baseline in (None, {**self.baseline(), "session_id": "different"}):
            with self.subTest(baseline=baseline):
                result = self.collect([self.final(self.models(fresh=100))], session_id="root",
                                      claude_version="2.1.277", claude_usage_before=baseline)
                self.assertIsNone(result["input_tokens"])

    def test_counter_reset_is_checked_per_model_and_component(self):
        models = self.models(fresh=9, output=8, read=100, write=10)
        result = self.collect([self.final(models)], session_id="root", claude_version="2.1.277",
                              claude_usage_before=self.baseline())
        self.assertIsNone(result["input_tokens"])
        self.assertEqual(result["output_tokens"], 5)
        self.assertEqual(result["coverage"]["output_tokens"], "complete")

    def test_codex_output_mismatch_does_not_downgrade_input(self):
        transcript = self.root / "rollout.jsonl"
        transcript.write_text(json.dumps({"type": "token_usage_record", "payload": {
            "thread_id": "root", "response_id": "a", "usage": {"input_tokens": 10, "output_tokens": 1}}}) + "\n")
        result = self.collect([{"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 7}}],
                              kind="codex", transcript_path=transcript)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertEqual(result["coverage"]["output_tokens"], "partial")

    def test_codex_missing_response_usage_uses_independent_turn_totals(self):
        transcript = self.root / "rollout.jsonl"
        transcript.write_text(json.dumps({"type": "token_usage_record", "payload": {
            "thread_id": "root", "response_id": "a"}}) + "\n")
        result = self.collect([{"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 7}}],
                              kind="codex", transcript_path=transcript)
        self.assertEqual(result["input_tokens"], 10)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertEqual(result["llm_calls"], 1)
        self.assertEqual(result["coverage"]["llm_calls"], "partial")

    def test_request_ledger_cannot_erase_a_larger_known_input_subtotal(self):
        path = self.root / "requests.jsonl"
        recorder = RequestRecorder(path, "invocation")
        for _ in range(2):
            request, attempt = recorder.start()
            recorder.usage(request, attempt, input_tokens=25)
            recorder.finish(request, attempt)
        recorder.complete()
        result = self.collect([
            {"type": "assistant", "message": {"id": "known", "usage": {"input_tokens": 100}}},
            {"type": "assistant", "message": {"id": "missing"}}, {"type": "result"},
        ], request_log_path=path, invocation_id="invocation")
        self.assertIsNone(result["input_tokens"])
        self.assertEqual(result["known_totals"]["input_tokens"], 100)
        self.assertEqual(result["coverage"]["input_tokens"], "partial")

    def test_provider_ledger_counts_logical_requests_and_retries_once(self):
        path = self.root / "requests.jsonl"
        recorder = RequestRecorder(path, "invocation")
        for request, attempt, responded, tokens in (("one", "try1", False, 0), ("one", "try2", True, 10),
                                                     ("two", "try3", True, 20)):
            recorder.start(request, attempt)
            recorder.usage(request, attempt, input_tokens=tokens)
            recorder.usage(request, attempt, input_tokens=tokens)
            recorder.finish(request, attempt, responded=responded)
        recorder.complete()
        result = self.collect([], request_log_path=path, invocation_id="invocation")
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(result["transport_attempts"], 3)
        self.assertEqual(result["llm_responses_completed"], 2)
        self.assertEqual(result["input_tokens"], 30)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertEqual(result["coverage"]["llm_calls"], "complete")
        self.assertIsNone(result["output_tokens"])

    def test_unfinished_or_unclosed_ledger_cannot_claim_complete(self):
        for finish, close in ((True, False), (False, True)):
            path = self.root / f"requests-{finish}-{close}.jsonl"
            recorder = RequestRecorder(path, "invocation")
            request, attempt = recorder.start()
            recorder.usage(request, attempt, input_tokens=10)
            if finish:
                recorder.finish(request, attempt)
            if close:
                recorder.complete()
            result = self.collect([], request_log_path=path, invocation_id="invocation")
            self.assertEqual(result["coverage"]["llm_calls"], "partial")
            self.assertEqual(result["coverage"]["input_tokens"], "partial")

    def test_bad_output_in_ledger_does_not_invalidate_input_or_dispatch_count(self):
        path = self.root / "requests.jsonl"
        recorder = RequestRecorder(path, "invocation")
        request, attempt = recorder.start()
        recorder.usage(request, attempt, input_tokens=10, output_tokens=-1)
        recorder.finish(request, attempt)
        recorder.complete()
        result = self.collect([], request_log_path=path, invocation_id="invocation")
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertEqual(result["coverage"]["llm_calls"], "complete")
        self.assertIsNone(result["output_tokens"])

    def test_aggregate_keeps_independent_coverage_and_reasons(self):
        first = self.collect([self.final(self.models())], session_id="root", session_is_fresh=True)
        second = copy.deepcopy(first)
        second["coverage"]["output_tokens"] = "partial"
        second["coverage_reasons"]["output_tokens"] = ["Missing final output usage."]
        result = aggregate_metrics([first, second])
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertEqual(result["coverage"]["output_tokens"], "partial")
        self.assertEqual(result["coverage_reasons"]["output_tokens"], ["Missing final output usage."])


class ClaudeVersionTests(unittest.TestCase):
    def test_scopes_and_explicit_override(self):
        self.assertEqual(usage_scope("2.1.276"), "invocation")
        self.assertEqual(usage_scope("2.1.277"), "session_cumulative")
        self.assertIsNone(usage_scope(None))
        self.assertEqual(usage_scope(None, "invocation"), "invocation")
        with self.assertRaises(ValueError):
            usage_settings({}, {"claude_usage_scope": "guess"}, {})

    def test_probe_and_custom_wrapper(self):
        with patch("agent_harness.claude_usage.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "2.1.277 (Claude Code)\n"
            self.assertEqual(detect_version("claude", Path("."), {})[0], "2.1.277")
            run.reset_mock()
            self.assertIsNone(detect_version(["wrapper", "claude"], Path("."), {})[0])
            run.assert_not_called()
