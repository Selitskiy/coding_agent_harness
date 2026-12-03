import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.metrics import METRIC_KEYS, aggregate_metrics, collect_metrics


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.stdout = self.root / "stdout.txt"

    def write(self, events, path=None):
        path = path or self.stdout
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        return path

    def collect(self, kind, events, status="completed", **kwargs):
        self.write(events)
        return collect_metrics(kind, "jsonl", self.stdout, status, **kwargs)

    @staticmethod
    def assistant(mid="m1", blocks=None, **usage):
        return {"type": "assistant", "message": {
            "id": mid, "content": blocks or [],
            "usage": {"input_tokens": 10, "output_tokens": 3,
                      "cache_read_input_tokens": 20, "cache_creation_input_tokens": 5, **usage},
        }}

    def test_claude_deduplicates_messages_but_keeps_each_tool_block(self):
        events = [self.assistant(blocks=[{"type": "tool_use", "id": "t1", "name": "Read"}]),
                  self.assistant(blocks=[{"type": "tool_use", "id": "t2", "name": "Bash"}], output_tokens=7),
                  self.assistant(blocks=[{"type": "tool_use", "id": "t1", "name": "Read"}], output_tokens=7),
                  {"type": "result", "usage": {"input_tokens": 10, "output_tokens": 7,
                   "cache_read_input_tokens": 20, "cache_creation_input_tokens": 5}}]
        result = self.collect("claude", events)
        self.assertEqual(result["llm_calls"], 1)
        self.assertEqual(result["coverage"]["llm_calls"], "partial")
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["subagents"], 0)
        self.assertEqual(result["input_tokens"], 35)
        self.assertEqual(result["output_tokens"], 7)
        self.assertEqual(result["coverage"]["output_tokens"], "complete")

    def test_claude_request_records_include_unanswered_request(self):
        transcript = self.write([
            {"type": "api-request", "id": "r1"}, self.assistant(),
            {"type": "api-request", "id": "r2"},
        ], self.root / "telemetry" / "sid.jsonl")
        result = self.collect("claude", [], "timeout", transcript_path=transcript)
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(result["coverage"]["llm_calls"], "partial")
        self.assertEqual(result["output_tokens"], 3)
        self.assertEqual(result["coverage"]["output_tokens"], "partial")

    def test_claude_transcript_and_stdout_do_not_duplicate_usage(self):
        transcript = self.write([{"type": "api-request", "id": "r1"}, self.assistant()],
                                self.root / "sid.jsonl")
        result = self.collect("claude", [self.assistant(), {"type": "result"}], transcript_path=transcript)
        self.assertEqual(result["llm_calls"], 1)
        self.assertEqual(result["coverage"]["llm_calls"], "complete")
        self.assertEqual(result["input_tokens"], 35)

    def test_claude_summary_only_has_unknown_calls(self):
        self.stdout.write_text(json.dumps({"num_turns": 52, "usage": {"input_tokens": 10, "output_tokens": 4}}))
        result = collect_metrics("claude", "json", self.stdout, "completed")
        self.assertIsNone(result["llm_calls"])
        self.assertIsNone(result["tool_calls"])
        self.assertIsNone(result["subagents"])
        self.assertEqual(result["input_tokens"], 10)

    def test_claude_response_counts_without_usage(self):
        result = self.collect("claude", [{"type": "assistant", "message": {"id": "m1", "content": []}},
                                         {"type": "result"}])
        self.assertEqual(result["llm_calls"], 1)
        self.assertIsNone(result["input_tokens"])

    def test_resumed_claude_uses_current_responses_over_cumulative_result(self):
        result = self.collect("claude", [self.assistant(), {"type": "result", "usage": {
            "input_tokens": 100, "output_tokens": 100,
        }, "modelUsage": {"model": {"inputTokens": 100, "outputTokens": 100}}}])
        self.assertEqual(result["input_tokens"], 35)
        self.assertEqual(result["output_tokens"], 3)
        self.assertEqual(result["coverage"]["input_tokens"], "partial")

    def test_claude_background_followup_reconciles_cumulative_model_usage(self):
        first = self.assistant("m1")
        followup = self.assistant("m2", input_tokens=4, output_tokens=8,
                                  cache_read_input_tokens=6, cache_creation_input_tokens=2)
        transcript = self.write([{"type": "api-request", "id": "r1"}, first,
                                 {"type": "api-request", "id": "r2"}, followup],
                                self.root / "sid.jsonl")
        initial_result = {"type": "result", "result_index": 0, "usage": first["message"]["usage"]}
        final_result = {"type": "result", "result_index": 1, "origin": {"kind": "task-notification"},
                        "usage": followup["message"]["usage"], "modelUsage": {
                            "model": {"inputTokens": 14, "outputTokens": 11,
                                      "cacheReadInputTokens": 26, "cacheCreationInputTokens": 7}}}
        # Some streams omit per-message usage; the transcript supplies it.
        events = [{"type": "assistant", "message": {"id": "m1"}}, initial_result,
                  {"type": "assistant", "message": {"id": "m2"}}, final_result, final_result]
        for status in ("completed", "timeout"):
            with self.subTest(status=status):
                result = self.collect("claude", events, status, transcript_path=transcript)
                expected = {"input_tokens": 47, "output_tokens": 11,
                            "cache_read_input_tokens": 26, "cache_creation_input_tokens": 7}
                for key, value in expected.items():
                    self.assertEqual(result[key], value)
                    self.assertEqual(result["coverage"][key], "complete" if status == "completed" else "partial")
                self.assertFalse(any("differs" in note for note in result["notes"]))

    def test_claude_cumulative_model_usage_includes_all_models(self):
        result = self.collect("claude", [self.assistant("m1"), self.assistant("m2"),
            {"type": "result", "usage": {"input_tokens": 1, "output_tokens": 1}, "modelUsage": {
                "model-a": {"inputTokens": 10, "outputTokens": 3,
                            "cacheReadInputTokens": 20, "cacheCreationInputTokens": 5},
                "model-b": {"inputTokens": 10, "outputTokens": 3,
                            "cacheReadInputTokens": 20, "cacheCreationInputTokens": 5}}}])
        self.assertEqual(result["input_tokens"], 70)
        self.assertEqual(result["output_tokens"], 6)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")

    def test_claude_current_result_usage_can_match_despite_cumulative_history(self):
        assistant = self.assistant()
        result = self.collect("claude", [assistant,
            {"type": "result", "usage": assistant["message"]["usage"], "modelUsage": {
                "model": {"inputTokens": 100, "outputTokens": 100}}}])
        self.assertEqual(result["input_tokens"], 35)
        self.assertEqual(result["output_tokens"], 3)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")

    def test_claude_does_not_reconcile_with_stale_or_malformed_model_usage(self):
        model_usage = {"model": {"inputTokens": 10, "outputTokens": 3,
                                 "cacheReadInputTokens": 20, "cacheCreationInputTokens": 5}}
        for invalid in (None, {**model_usage, "missing-model": None},
                        {**model_usage, "missing-model": {}},
                        {"model": {"inputTokens": 100, "outputTokens": 100}}):
            with self.subTest(model_usage=invalid):
                result = self.collect("claude", [self.assistant(),
                    {"type": "result", "usage": {"input_tokens": 1, "output_tokens": 1},
                     "modelUsage": model_usage},
                    {"type": "result", "usage": {"input_tokens": 1, "output_tokens": 1},
                     "modelUsage": invalid}])
                self.assertEqual(result["input_tokens"], 35)
                self.assertEqual(result["coverage"]["input_tokens"], "partial")
                self.assertTrue(any("differs" in note for note in result["notes"]))

    def test_claude_children_deduplicate_identity_and_usage(self):
        transcript = self.write([{"type": "api-request", "id": "r1"},
                                 self.assistant(blocks=[{"type": "tool_use", "id": "launch", "name": "Agent"}])],
                                self.root / "sid.jsonl")
        self.write([{"type": "api-request", "id": "r2", "agentId": "abc"}, self.assistant("m2")],
                   self.root / "sid" / "subagents" / "agent-abc.jsonl")
        result = self.collect("claude", [{"hook_event_name": "SubagentStart", "agent_id": "abc"},
                                        {"hook_event_name": "SubagentStart", "agent_id": "abc"},
                                        {"type": "result"}], transcript_path=transcript)
        self.assertEqual(result["subagents"], 1)
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(result["input_tokens"], 70)
        self.assertEqual(result["subagent_ids"], ["abc"])
        self.assertEqual(result["coverage"]["subagents"], "partial")

    def test_claude_tool_result_resolves_child_launch_identity(self):
        result = self.collect("claude", [
            self.assistant(blocks=[{"type": "tool_use", "id": "launch", "name": "Agent"}]),
            {"type": "user", "toolUseResult": {"agentId": "abc"}, "message": {
                "content": [{"type": "tool_result", "tool_use_id": "launch"}]}},
            {"type": "result"},
        ])
        self.assertEqual(result["subagent_ids"], ["abc"])
        self.assertEqual(result["coverage"]["subagents"], "complete")

    def test_codex_lifecycle_counts_each_tool_once_and_cache_is_subset(self):
        events = [{"type": "thread.started", "thread_id": "root"}]
        for stage in ("started", "updated", "completed"):
            events.append({"type": "item." + stage, "item": {"id": "i1", "type": "command_execution"}})
        events.extend([{"type": "item.completed", "item": {"id": "m1", "type": "agent_message"}},
                       {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 80,
                                                              "output_tokens": 12, "reasoning_output_tokens": 4}}])
        result = self.collect("codex", events)
        self.assertEqual(result["tool_calls"], 1)
        self.assertIsNone(result["llm_calls"])
        self.assertIsNone(result["subagents"])
        self.assertEqual(result["input_tokens"], 100)
        self.assertEqual(result["cache_read_input_tokens"], 80)
        self.assertEqual(result["output_tokens"], 12)

    def test_codex_rollouts_filter_inherited_usage_and_deduplicate_calls(self):
        root_meta = {"type": "session_meta", "payload": {"id": "root"}}
        call = {"type": "response_item", "payload": {
            "type": "function_call", "call_id": "call1", "name": "spawn_agent"}}
        root_usage = {"type": "token_usage_record", "payload": {
            "thread_id": "root", "response_id": "resp1", "usage": {"input_tokens": 100, "output_tokens": 4}}}
        transcript = self.write([root_meta, call, root_usage], self.root / "rollout.jsonl")
        self.write([{"type": "session_meta", "payload": {"id": "child"}},
                    root_meta, call, root_usage,
                    {"type": "token_usage_record", "payload": {"thread_id": "child", "response_id": "resp2",
                     "usage": {"input_tokens": 20, "output_tokens": 2}}},
                    {"type": "response_item", "payload": {"type": "custom_tool_call", "call_id": "call2", "name": "apply_patch"}}],
                   self.root / "rollout" / "subagents" / "child.jsonl")
        result = self.collect("codex", [{"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 4}}],
                              transcript_path=transcript)
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["subagents"], 1)
        self.assertEqual(result["input_tokens"], 120)
        self.assertEqual(result["output_tokens"], 6)

    def test_codex_incomplete_rollout_usage_is_not_complete(self):
        transcript = self.write([
            {"type": "session_meta", "payload": {"id": "root"}},
            {"type": "token_usage_record", "payload": {"thread_id": "root", "response_id": "resp1",
             "usage": {"input_tokens": 10, "output_tokens": 2}}},
        ], self.root / "rollout.jsonl")
        result = self.collect("codex", [{"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 20}}],
                              transcript_path=transcript)
        self.assertEqual(result["input_tokens"], 10)
        self.assertEqual(result["coverage"]["input_tokens"], "partial")

    def test_prior_terminal_event_does_not_make_timeout_complete(self):
        result = self.collect("claude", [self.assistant(), {"type": "result"}], "timeout")
        self.assertEqual(result["coverage"]["input_tokens"], "partial")

    def test_invalid_enum_and_lifecycle_fields_do_not_crash(self):
        result = self.collect("claude", [{"type": []}, self.assistant(blocks=[{
            "type": "tool_use", "id": "t", "name": {}}])])
        self.assertEqual(result["tool_calls"], 1)
        result = self.collect("codex", [
            {"type": "response_item", "payload": {"type": [], "call_id": []}},
            {"type": "item.started", "item": {"type": {}, "id": "x"}},
            {"type": "item.started", "item": {"type": "collab_tool_call", "id": "y", "tool": "spawn_agent",
                                               "receiver_thread_ids": None}},
        ])
        self.assertEqual(result["tool_calls"], 1)
        result = self.collect("opencode", [{"type": "step_finish", "part": {"reason": [], "tokens": {
            "input": 10, "output": 2}}}])
        self.assertEqual(result["output_tokens"], 2)

    def test_opencode_steps_tools_and_version_sensitive_reasoning(self):
        # Current output excludes reasoning; older output includes it.
        first = {"type": "step_finish", "part": {"id": "s1", "reason": "tool-calls", "tokens": {
            "input": 10, "output": 4, "reasoning": 3, "cache": {"read": 20, "write": 5}, "total": 42}}}
        second = {"type": "step_finish", "part": {"id": "s2", "reason": "stop", "tokens": {
            "input": 10, "output": 7, "reasoning": 3, "cache": {"read": 20, "write": 5}, "total": 42}}}
        tool = {"type": "tool_use", "part": {"id": "part", "callID": "call", "tool": "read"}}
        result = self.collect("opencode", [tool, tool, first, first, second])
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["subagents"], 0)
        self.assertEqual(result["input_tokens"], 70)
        self.assertEqual(result["output_tokens"], 14)

    def test_opencode_ambiguous_reasoning_is_partial_lower_bound(self):
        result = self.collect("opencode", [{"type": "step_finish", "part": {"id": "s1", "tokens": {
            "input": 5, "output": 2, "reasoning": 3}}}])
        self.assertEqual(result["output_tokens"], 2)
        self.assertEqual(result["coverage"]["output_tokens"], "partial")

    def test_opencode_resuming_child_does_not_count_new_identity(self):
        result = self.collect("opencode", [
            {"type": "tool_use", "part": {"callID": call, "tool": "task", "state": {
                "metadata": {"sessionId": "child"}}}} for call in ("launch", "resume")])
        self.assertEqual(result["subagents"], 1)
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["coverage"]["tool_calls"], "partial")

    def test_malformed_and_nonobject_rows_do_not_discard_valid_events(self):
        self.write([self.assistant(), [], None])
        with self.stdout.open("a") as stream:
            stream.write('{"unfinished":')
        result = collect_metrics("claude", "jsonl", self.stdout, "nonzero_exit")
        self.assertEqual(result["llm_calls"], 1)
        self.assertEqual(result["input_tokens"], 35)
        self.assertEqual(result["coverage"]["input_tokens"], "partial")
        self.assertTrue(any("Malformed" in note for note in result["notes"]))

    def test_empty_failed_and_generic_text_have_unknown_metrics(self):
        result = self.collect("claude", [], "timeout")
        self.assertTrue(all(result[key] is None for key in METRIC_KEYS))
        self.stdout.write_text("hello")
        result = collect_metrics("generic", "text", self.stdout, "completed")
        self.assertTrue(all(result[key] is None for key in METRIC_KEYS))

    def test_aggregate_unknown_contribution_is_not_zero(self):
        known = self.collect("claude", [self.assistant(), {"type": "result"}])
        missing = self.collect("claude", [], "timeout")
        result = aggregate_metrics([known, missing])
        self.assertIsNone(result["input_tokens"])
        self.assertEqual(result["known_totals"]["input_tokens"], 35)
        self.assertEqual(result["coverage"]["input_tokens"], "partial")
        both = aggregate_metrics([known, known])
        self.assertEqual(both["input_tokens"], 70)
        self.assertEqual(both["tool_calls"], 0)

    def test_aggregate_resumed_children_by_identity(self):
        child = self.collect("opencode", [{"type": "tool_use", "part": {
            "callID": "launch", "tool": "task", "state": {"metadata": {"sessionId": "child"}}}}])
        result = aggregate_metrics([child, child])
        self.assertEqual(result["subagents"], 1)
        self.assertEqual(result["subagent_ids"], ["child"])
        self.assertEqual(result["coverage"]["subagents"], "complete")
        without_identity = {key: value for key, value in child.items() if key != "subagent_ids"}
        result = aggregate_metrics([child, without_identity])
        self.assertEqual(result["subagents"], 2)
        self.assertEqual(result["coverage"]["subagents"], "partial")
        missing = self.collect("claude", [], "timeout")
        result = aggregate_metrics([child, child, missing])
        self.assertIsNone(result["subagents"])
        self.assertEqual(result["known_totals"]["subagents"], 1)
        nested = aggregate_metrics([result, result])
        self.assertIsNone(nested["subagents"])
        self.assertEqual(nested["known_totals"]["subagents"], 1)
        self.assertEqual(nested["subagent_ids"], ["child"])

    def test_nested_retry_aggregate_keeps_known_subtotals(self):
        known = self.collect("claude", [self.assistant(), {"type": "result"}])
        missing = self.collect("claude", [], "timeout")
        retries = aggregate_metrics([known, missing])
        result = aggregate_metrics([retries, known])
        self.assertIsNone(result["llm_calls"])
        self.assertEqual(result["known_totals"]["llm_calls"], 2)
        self.assertIsNone(result["input_tokens"])
        self.assertEqual(result["known_totals"]["input_tokens"], 70)


if __name__ == "__main__":
    unittest.main()
