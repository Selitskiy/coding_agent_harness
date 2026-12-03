import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.metrics import aggregate_metrics, collect_metrics


class ToolCallTypesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stdout = self.root / "stdout.txt"

    def write(self, events, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        return path

    def collect(self, kind, events, status="completed", **kwargs):
        self.write(events, self.stdout)
        return collect_metrics(kind, "jsonl", self.stdout, status, **kwargs)

    @staticmethod
    def assistant(message_id, *tools):
        return {"type": "assistant", "message": {"id": message_id, "content": list(tools)}}

    @staticmethod
    def tool(call_id, name=None):
        return {"type": "tool_use", "id": call_id, "name": name}

    def test_claude_deduplicates_types_across_sources_and_enriches_missing_names(self):
        transcript = self.write([
            self.assistant("response-1", self.tool("bash-1", "Bash"), self.tool("edit-1")),
        ], self.root / "telemetry" / "session.jsonl")
        result = self.collect("claude", [
            self.assistant("response-1", self.tool("bash-1"), self.tool("edit-1", "Edit")),
            self.assistant("response-1", self.tool("bash-1", "Bash")),
            self.assistant("response-2", self.tool("bash-2", "Bash")),
            {"type": "result"},
        ], transcript_path=transcript)
        self.assertEqual(result["tool_calls"], 3)
        self.assertEqual(result["tool_calls_by_type"], {"Bash": 2, "Edit": 1})
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "complete")

    def test_claude_unknown_names_keep_total_calls_and_mark_breakdown_partial(self):
        result = self.collect("claude", [
            self.assistant("response", self.tool("missing"), self.tool("invalid", {"name": "Read"})),
            {"type": "result"},
        ])
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["coverage"]["tool_calls"], "complete")
        self.assertEqual(result["tool_calls_by_type"], {"unknown": 2})
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "partial")

    def test_claude_child_transcript_types_join_parent_types_once(self):
        launch = self.assistant("root-response", self.tool("launch", "Agent"))
        transcript = self.write([launch], self.root / "telemetry" / "session.jsonl")
        child = self.assistant("child-response", self.tool("child-call", "Bash"))
        child.update(agentId="worker", parent_tool_use_id="launch")
        self.write([child, child], transcript.with_suffix("") / "subagents" / "agent-worker.jsonl")
        result = self.collect("claude", [launch, {"type": "result"}], transcript_path=transcript)
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["tool_calls_by_type"], {"Agent": 1, "Bash": 1})
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "complete")

    def test_timeout_and_malformed_telemetry_keep_observed_types_partial(self):
        events = [self.assistant("response", self.tool("read", "Read")), {"type": "result"}]
        result = self.collect("claude", events, "timeout")
        self.assertEqual(result["tool_calls_by_type"], {"Read": 1})
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "partial")
        self.write(events, self.stdout)
        with self.stdout.open("a") as stream:
            stream.write('{"truncated":')
        result = collect_metrics("claude", "jsonl", self.stdout, "completed")
        self.assertEqual(result["tool_calls_by_type"], {"Read": 1})
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "partial")

    def test_unknown_tool_activity_is_distinct_from_a_known_zero(self):
        for kind, events in (("claude", [{"type": "result", "usage": {"input_tokens": 1}}]),
                             ("generic", [{"usage": {"input_tokens": 1}}]),
                             ("opencode", [])):
            with self.subTest(kind=kind):
                result = self.collect(kind, events)
                self.assertIsNone(result["tool_calls_by_type"])
                self.assertEqual(result["coverage"]["tool_calls_by_type"], "unavailable")
        result = self.collect("claude", [self.assistant("response"), {"type": "result"}])
        self.assertEqual(result["tool_calls_by_type"], {})
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "complete")

    def test_codex_lifecycle_events_count_each_named_tool_once(self):
        events = [{"type": "thread.started", "thread_id": "root"}]
        for stage in ("started", "updated", "completed"):
            events.append({"type": "item." + stage, "item": {
                "id": "command", "type": "command_execution"}})
        events.extend([
            {"type": "item.completed", "item": {"id": "mcp", "type": "mcp_tool_call", "tool": "find_document"}},
            {"type": "turn.completed"},
        ])
        result = self.collect("codex", events)
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["tool_calls_by_type"], {"command_execution": 1, "find_document": 1})
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "complete")

    def test_codex_rollout_breakdown_uses_the_same_source_as_the_total(self):
        events = [
            {"type": "response_item", "payload": {
                "type": "function_call", "call_id": "command", "name": "exec_command"}},
            {"type": "response_item", "payload": {
                "type": "custom_tool_call", "call_id": "patch", "name": "apply_patch"}},
        ]
        events.append(events[0])
        for tool in ("web_search", "image_generation", "computer"):
            events.append({"type": "response_item", "payload": {"type": tool + "_call", "id": tool}})
        transcript = self.write(events, self.root / "rollout.jsonl")
        result = self.collect("codex", [
            {"type": "item.completed", "item": {"id": "cli-command", "type": "command_execution"}},
            {"type": "turn.completed"},
        ], transcript_path=transcript)
        self.assertEqual(result["tool_calls"], 5)
        self.assertEqual(result["tool_calls_by_type"], {
            "exec_command": 1, "apply_patch": 1, "web_search": 1, "image_generation": 1, "computer": 1})
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "complete")

    def test_codex_later_lifecycle_record_supplies_the_tool_name(self):
        result = self.collect("codex", [
            {"type": "item.started", "item": {"id": "mcp", "type": "mcp_tool_call"}},
            {"type": "item.completed", "item": {
                "id": "mcp", "type": "mcp_tool_call", "tool": "find_document"}},
            {"type": "item.updated", "item": {"id": "mcp", "type": "mcp_tool_call"}},
            {"type": "turn.completed"},
        ])
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["tool_calls_by_type"], {"find_document": 1})

    def test_codex_fewer_rollout_calls_keep_type_coverage_partial(self):
        transcript = self.write([{"type": "response_item", "payload": {
            "type": "function_call", "call_id": "call", "name": "exec_command"}}],
            self.root / "rollout.jsonl")
        result = self.collect("codex", [
            {"type": "item.completed", "item": {"id": "cli-1", "type": "command_execution"}},
            {"type": "item.completed", "item": {"id": "cli-2", "type": "command_execution"}},
            {"type": "turn.completed"},
        ], transcript_path=transcript)
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["tool_calls_by_type"], {"exec_command": 1})
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "partial")

    def test_opencode_types_follow_call_ids_and_legacy_ids(self):
        read = {"type": "tool_use", "part": {"callID": "read", "id": "part", "tool": "read"}}
        result = self.collect("opencode", [read, read,
            {"type": "tool_use", "part": {"callID": "read-2", "tool": "read"}},
            {"type": "tool_use", "part": {"id": "bash", "tool": "bash"}},
            {"type": "step_finish", "part": {"id": "step", "reason": "stop"}},
        ])
        self.assertEqual(result["tool_calls"], 3)
        self.assertEqual(result["tool_calls_by_type"], {"read": 2, "bash": 1})
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "complete")

    def test_aggregate_sums_each_type_across_attempts(self):
        initial = self.collect("claude", [
            self.assistant("initial", self.tool("bash-1", "Bash"), self.tool("read", "Read")),
            {"type": "result"},
        ])
        followup = self.collect("claude", [
            self.assistant("followup", self.tool("bash-2", "Bash"), self.tool("edit", "Edit")),
            {"type": "result"},
        ])
        result = aggregate_metrics([initial, followup])
        self.assertEqual(result["tool_calls"], 4)
        self.assertEqual(result["tool_calls_by_type"], {"Bash": 2, "Read": 1, "Edit": 1})
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "complete")

    def test_aggregate_missing_and_partial_attempts_keep_known_type_subtotals(self):
        known = self.collect("claude", [
            self.assistant("response", self.tool("bash", "Bash")), {"type": "result"},
        ])
        absent = self.collect("claude", [], "timeout")
        legacy = {"tool_calls": 2, "coverage": {"tool_calls": "complete"}}
        partial = self.collect("claude", [self.assistant("partial", self.tool("read", "Read"))], "timeout")
        for other in (absent, legacy, partial):
            with self.subTest(other=other):
                result = aggregate_metrics([known, other])
                expected = {"Bash": 1, "Read": 1} if other is partial else {"Bash": 1}
                self.assertEqual(result["tool_calls_by_type"], expected)
                self.assertEqual(result["coverage"]["tool_calls_by_type"], "partial")
        result = aggregate_metrics([absent, legacy])
        self.assertIsNone(result["tool_calls_by_type"])
        self.assertEqual(result["coverage"]["tool_calls_by_type"], "unavailable")


if __name__ == "__main__":
    unittest.main()
