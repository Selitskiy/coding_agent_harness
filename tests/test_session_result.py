import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.runner import _extract_result


class SessionResultTests(unittest.TestCase):
    def extract(self, kind, events):
        with tempfile.TemporaryDirectory() as temporary:
            stdout = Path(temporary) / "stdout.txt"
            stdout.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
            return _extract_result("jsonl", stdout, kind=kind)

    def test_claude_and_opencode_ignore_thread_and_child_session_ids(self):
        for kind, identity in (("claude", {"session_id": "root-session"}),
                               ("opencode", {"sessionID": "root-session"})):
            with self.subTest(kind=kind):
                result = self.extract(kind, [
                    {"type": "thread.started", "thread_id": "unrelated-before"},
                    {"type": "assistant", "parent_tool_use_id": "tool-child",
                     "session_id": "child-session", "sessionID": "child-session"},
                    {"type": "system", **identity},
                    {"type": "thread.started", "thread_id": "unrelated-after"},
                    {"type": "system", "session_id": "later-session", "sessionID": "later-session"},
                ])
                self.assertEqual(result["session_id"], "root-session")

    def test_claude_and_opencode_require_their_own_session_event(self):
        for kind in ("claude", "opencode"):
            with self.subTest(kind=kind):
                result = self.extract(kind, [{"type": "thread.started", "thread_id": "other-thread"}])
                self.assertIsNone(result["session_id"])


if __name__ == "__main__":
    unittest.main()
