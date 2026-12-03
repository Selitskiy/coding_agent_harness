import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.metrics import TOKEN_KEYS, collect_metrics


class ClaudeSessionUsageTests(unittest.TestCase):
    SESSION_ID = "fresh-session"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stdout = self.root / "stdout.txt"

    def write(self, events, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        return path

    def collect(self, events, *, status="completed", **kwargs):
        self.write(events, self.stdout)
        return collect_metrics("claude", "jsonl", self.stdout, status, **kwargs)

    @staticmethod
    def assistant(message_id="response", *, fresh=10, output=3, read=20, write=5):
        return {"type": "assistant", "message": {"id": message_id, "content": [], "usage": {
            "input_tokens": fresh, "output_tokens": output,
            "cache_read_input_tokens": read, "cache_creation_input_tokens": write}}}

    @staticmethod
    def model_usage(*, fresh=17, output=12, read=40, write=11):
        return {"model": {"inputTokens": fresh, "outputTokens": output,
                          "cacheReadInputTokens": read, "cacheCreationInputTokens": write}}

    def result(self, model_usage=None, *, session_id=SESSION_ID, index=0):
        event = {"type": "result", "session_id": session_id, "result_index": index,
                 "usage": {"input_tokens": 1, "output_tokens": 1}}
        if model_usage is not None:
            event["modelUsage"] = model_usage
        return event

    def assert_tokens(self, result, expected, coverage):
        self.assertEqual({key: result[key] for key in TOKEN_KEYS}, expected)
        self.assertEqual({key: result["coverage"][key] for key in TOKEN_KEYS},
                         coverage if isinstance(coverage, dict) else dict.fromkeys(TOKEN_KEYS, coverage))

    def test_fresh_session_totals_include_usage_missing_from_response_records(self):
        result = self.collect([self.assistant(), self.result(self.model_usage())],
                              session_id=self.SESSION_ID, session_is_fresh=True)
        self.assert_tokens(result, {"input_tokens": 68, "output_tokens": 12,
                                   "cache_read_input_tokens": 40, "cache_creation_input_tokens": 11}, "complete")

    def test_latest_session_snapshot_is_not_added_to_previous_results_or_deltas(self):
        first = self.result(self.model_usage(fresh=12, output=5, read=22, write=6))
        latest = self.result(self.model_usage(fresh=21, output=15, read=50, write=15), index=1)
        result = self.collect([
            self.assistant("response-1"), first,
            self.assistant("response-2", fresh=4, output=8, read=6, write=2), latest, latest,
        ], session_id=self.SESSION_ID, session_is_fresh=True)
        self.assert_tokens(result, {"input_tokens": 86, "output_tokens": 15,
                                   "cache_read_input_tokens": 50, "cache_creation_input_tokens": 15}, "complete")

    def test_session_snapshot_sums_models_and_cache_components(self):
        models = {
            "main": {"inputTokens": 10, "outputTokens": 3,
                     "cacheReadInputTokens": 20, "cacheCreationInputTokens": 5},
            "compaction": {"inputTokens": 5, "outputTokens": 4,
                           "cacheReadInputTokens": 7, "cacheCreationInputTokens": 2},
        }
        result = self.collect([self.assistant(), self.result(models)],
                              session_id=self.SESSION_ID, session_is_fresh=True)
        self.assert_tokens(result, {"input_tokens": 49, "output_tokens": 7,
                                   "cache_read_input_tokens": 27, "cache_creation_input_tokens": 7}, "complete")

    def test_valid_session_usage_can_fill_absent_per_response_usage(self):
        response = {"type": "assistant", "message": {"id": "response", "content": []}}
        for events in ([response, self.result(self.model_usage())], [self.result(self.model_usage())]):
            with self.subTest(events=events):
                result = self.collect(events, session_id=self.SESSION_ID, session_is_fresh=True)
                self.assert_tokens(result, {"input_tokens": 68, "output_tokens": 12,
                                           "cache_read_input_tokens": 40, "cache_creation_input_tokens": 11},
                                   "complete")

    def test_missing_cache_components_do_not_establish_trustworthy_session_totals(self):
        for omitted in ("cacheReadInputTokens", "cacheCreationInputTokens"):
            with self.subTest(omitted=omitted):
                models = self.model_usage(fresh=20, output=10, read=0, write=0)
                del models["model"][omitted]
                result = self.collect([
                    self.assistant(fresh=10, read=0, write=0), self.result(models),
                ], session_id=self.SESSION_ID, session_is_fresh=True)
                self.assertEqual(result["input_tokens"], 10)
                self.assertEqual(result["coverage"]["input_tokens"], "partial")
                self.assertEqual(result["output_tokens"], 10)
                self.assertEqual(result["coverage"]["output_tokens"], "complete")
                affected = "cache_read_input_tokens" if omitted == "cacheReadInputTokens" else "cache_creation_input_tokens"
                self.assertEqual(result["coverage"][affected], "partial")

    def test_unknown_and_resumed_session_scope_preserve_current_response_totals(self):
        events = [self.assistant(), self.result(self.model_usage(fresh=100, output=100, read=100, write=100))]
        for options in ({}, {"session_id": self.SESSION_ID},
                        {"session_id": self.SESSION_ID, "session_is_fresh": False},
                        {"session_is_fresh": True}):
            with self.subTest(options=options):
                result = self.collect(events, **options)
                self.assert_tokens(result, {"input_tokens": 35, "output_tokens": 3,
                                           "cache_read_input_tokens": 20, "cache_creation_input_tokens": 5},
                                   "partial")

    def test_fresh_flag_requires_a_matching_root_result_session_id(self):
        for session_id in ("different-session", None):
            with self.subTest(session_id=session_id):
                event = self.result(self.model_usage(), session_id=session_id)
                if session_id is None:
                    del event["session_id"]
                result = self.collect([self.assistant(), event],
                                      session_id=self.SESSION_ID, session_is_fresh=True)
                self.assert_tokens(result, {"input_tokens": 35, "output_tokens": 3,
                                           "cache_read_input_tokens": 20, "cache_creation_input_tokens": 5},
                                   "partial")

    def test_snapshot_validation_is_per_metric_and_input_checks_cache_components(self):
        cases = [
            (self.model_usage(fresh=0, read=0, write=0), [35, 12, 20, 5], ["partial", "complete", "partial", "partial"]),
            (self.model_usage(output=2), [68, 3, 40, 11], ["complete", "partial", "complete", "complete"]),
            (self.model_usage(fresh=100, read=19), [35, 12, 20, 11], ["partial", "complete", "partial", "complete"]),
            (self.model_usage(fresh=100, write=4), [35, 12, 40, 5], ["partial", "complete", "complete", "partial"]),
        ]
        for models, values, coverage in cases:
            with self.subTest(models=models):
                result = self.collect([self.assistant(), self.result(models)],
                                      session_id=self.SESSION_ID, session_is_fresh=True)
                self.assert_tokens(result, dict(zip(TOKEN_KEYS, values)), dict(zip(TOKEN_KEYS, coverage)))

    def test_missing_response_input_does_not_hide_other_observed_input_from_validation(self):
        missing_input = {"type": "assistant", "message": {
            "id": "missing-input", "content": [], "usage": {"output_tokens": 2}}}
        result = self.collect([
            self.assistant("known-input", fresh=100, output=3, read=0, write=0),
            missing_input, self.result(self.model_usage(fresh=50, output=10, read=0, write=0)),
        ], session_id=self.SESSION_ID, session_is_fresh=True)
        self.assertIsNone(result["input_tokens"])
        self.assertEqual(result["coverage"]["input_tokens"], "partial")
        self.assertEqual(result["output_tokens"], 10)
        self.assertEqual(result["coverage"]["output_tokens"], "complete")

    def test_known_cache_input_still_constrains_snapshot_when_fresh_input_is_missing(self):
        result = self.collect([
            self.assistant(fresh=None, output=3, read=100, write=0),
            self.result(self.model_usage(fresh=0, output=10, read=50, write=0)),
        ], session_id=self.SESSION_ID, session_is_fresh=True)
        self.assertIsNone(result["input_tokens"])
        self.assertEqual(result["coverage"]["input_tokens"], "partial")
        self.assertEqual(result["output_tokens"], 10)
        self.assertEqual(result["cache_read_input_tokens"], 100)
        self.assertEqual(result["coverage"]["output_tokens"], "complete")
        self.assertEqual(result["coverage"]["cache_read_input_tokens"], "partial")

    def test_latest_missing_or_malformed_snapshot_does_not_reuse_stale_totals(self):
        invalid_models = (None, [], {}, {"model": None},
                          {"model": {"inputTokens": 100}},
                          {"model": {"inputTokens": 100, "outputTokens": -1}})
        for model_usage in invalid_models:
            with self.subTest(model_usage=model_usage):
                result = self.collect([
                    self.assistant(), self.result(self.model_usage()), self.result(model_usage, index=1),
                ], session_id=self.SESSION_ID, session_is_fresh=True)
                self.assert_tokens(result, {"input_tokens": 35, "output_tokens": 3,
                                           "cache_read_input_tokens": 20, "cache_creation_input_tokens": 5},
                                   "partial")

    def test_root_result_without_usage_clears_previous_session_snapshot(self):
        result = self.collect([
            self.assistant(), self.result(self.model_usage()),
            {"type": "result", "session_id": self.SESSION_ID, "result_index": 1},
        ], session_id=self.SESSION_ID, session_is_fresh=True)
        self.assert_tokens(result, {"input_tokens": 35, "output_tokens": 3,
                                   "cache_read_input_tokens": 20, "cache_creation_input_tokens": 5}, "partial")

    def test_missing_session_cache_fields_do_not_invalidate_output(self):
        response = self.assistant()
        final = self.result({"model": {"inputTokens": 10, "outputTokens": 3}})
        final["usage"] = response["message"]["usage"]
        result = self.collect([response, final], session_id=self.SESSION_ID, session_is_fresh=True)
        self.assert_tokens(result, dict(zip(TOKEN_KEYS, [35, 3, 20, 5])),
                           dict(zip(TOKEN_KEYS, ["partial", "complete", "partial", "partial"])))

    def test_root_model_usage_remains_authoritative_without_a_per_result_usage_field(self):
        final = self.result(self.model_usage())
        del final["usage"]
        result = self.collect([self.assistant(), final],
                              session_id=self.SESSION_ID, session_is_fresh=True)
        self.assert_tokens(result, {"input_tokens": 68, "output_tokens": 12,
                                   "cache_read_input_tokens": 40, "cache_creation_input_tokens": 11}, "complete")

    def test_child_result_cannot_replace_matching_root_session_snapshot(self):
        transcript = self.write([
            self.assistant("root-response"),
            self.result(self.model_usage(fresh=50, output=30, read=80, write=20)),
        ], self.root / "telemetry" / "session.jsonl")
        self.write([
            self.assistant("child-response"),
            self.result(self.model_usage(fresh=999, output=999, read=999, write=999), session_id="child"),
        ], transcript.with_suffix("") / "subagents" / "agent-child.jsonl")
        result = self.collect([], transcript_path=transcript,
                              session_id=self.SESSION_ID, session_is_fresh=True)
        self.assert_tokens(result, {"input_tokens": 150, "output_tokens": 30,
                                   "cache_read_input_tokens": 80, "cache_creation_input_tokens": 20}, "complete")

    def test_root_session_snapshot_must_also_cover_observed_child_usage(self):
        transcript = self.write([
            self.assistant("root-response"),
            self.result(self.model_usage(fresh=10, output=3, read=20, write=5)),
        ], self.root / "telemetry" / "session.jsonl")
        self.write([self.assistant("child-response")],
                   transcript.with_suffix("") / "subagents" / "agent-child.jsonl")
        result = self.collect([], transcript_path=transcript,
                              session_id=self.SESSION_ID, session_is_fresh=True)
        self.assert_tokens(result, {"input_tokens": 70, "output_tokens": 6,
                                   "cache_read_input_tokens": 40, "cache_creation_input_tokens": 10}, "partial")

    def test_incomplete_invocation_keeps_recorded_session_totals_partial(self):
        for status in ("timeout", "interrupted", "launch_error"):
            with self.subTest(status=status):
                result = self.collect([self.assistant(), self.result(self.model_usage())], status=status,
                                      session_id=self.SESSION_ID, session_is_fresh=True)
                self.assert_tokens(result, {"input_tokens": 68, "output_tokens": 12,
                                           "cache_read_input_tokens": 40, "cache_creation_input_tokens": 11},
                                   "partial")


if __name__ == "__main__":
    unittest.main()
