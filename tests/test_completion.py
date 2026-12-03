import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.completion import completion_marker_found


class CompletionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.stdout = Path(temporary.name) / "stdout.txt"

    def events(self, events):
        self.stdout.write_text("\n".join(json.dumps(event) for event in events))
        return {"output_format": "jsonl"}

    def test_claude_terminal_result_overrides_tool_output_and_earlier_results(self):
        result = self.events([
            {"type": "user", "message": {"content": [{"type": "tool_result", "content": "DONE"}]}},
            {"type": "result", "result": "DONE"},
            {"type": "result", "result": "OpenMP failed"},
        ])
        self.assertFalse(completion_marker_found(result, self.stdout, "DONE"))
        self.events([{"type": "result", "result": "Completed.\n**DONE**"}])
        self.assertTrue(completion_marker_found(result, self.stdout, "DONE"))

    def test_codex_uses_last_agent_message_not_command_output(self):
        result = self.events([
            {"type": "item.completed", "item": {"type": "agent_message", "text": "DONE"}},
            {"type": "item.completed", "item": {"type": "command_execution", "aggregated_output": "DONE"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Still unfinished"}},
        ])
        self.assertFalse(completion_marker_found(result, self.stdout, "DONE"))

    def test_opencode_uses_last_message_and_preserves_its_text_parts(self):
        result = self.events([
            {"type": "text", "part": {"messageID": "early", "text": "DONE"}},
            {"type": "text", "part": {"messageID": "final", "text": "Still unfinished"}},
        ])
        self.assertFalse(completion_marker_found(result, self.stdout, "DONE"))
        self.events([
            {"type": "text", "part": {"messageID": "final", "text": "DO"}},
            {"type": "text", "part": {"messageID": "final", "text": "NE"}},
        ])
        self.assertTrue(completion_marker_found(result, self.stdout, "DONE"))

    def test_json_requires_result_string_and_plain_text_uses_stdout(self):
        self.stdout.write_text('Tool output: DONE\n')
        self.assertFalse(completion_marker_found(
            {"output_format": "json", "parsed_output": {"diagnostic": "DONE"}}, self.stdout, "DONE"))
        self.assertTrue(completion_marker_found({"output_format": "text"}, self.stdout, "DONE"))
        self.assertIsNone(completion_marker_found({}, self.stdout, None))


if __name__ == "__main__":
    unittest.main()
