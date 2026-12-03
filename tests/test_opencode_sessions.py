import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.metrics import collect_metrics
from agent_harness.opencode_sessions import settings, snapshot


class OpenCodeSessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stdout = self.root / "stdout.jsonl"
        self.stdout.write_text("")

    def record(self, session="root", message="one", fresh=10, **changes):
        return {"session_id": session, "message_id": message, "kind": "assistant", "finished": True,
                "tokens": {"input": fresh, "output": 2, "reasoning": 3, "cache": {"read": 20, "write": 5}, **changes}}

    def capture(self, records=None, **changes):
        return {"root_session_id": "root", "api": "v2", "complete": True,
                "sessions": ["root", "child"], "records": records if records is not None else [self.record(), self.record("child")],
                "notes": [], **changes}

    def collect(self, captured, **kwargs):
        return collect_metrics("opencode", "jsonl", self.stdout, "completed", opencode_version="2.4.1",
                               opencode_session_snapshot=captured, **kwargs)

    def test_root_children_and_compaction_are_counted_once(self):
        result = self.collect(self.capture([self.record(), self.record("child"),
                                           {**self.record(message="compact", fresh=5), "kind": "compaction"}]))
        self.assertEqual(result["input_tokens"], 100)
        self.assertEqual(result["output_tokens"], 15)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertEqual(result["metric_sources"]["input_tokens"], "opencode.session_tree")

    def test_continuation_excludes_prelaunch_messages(self):
        before = self.capture()
        after = self.capture([*before["records"], self.record(message="new", fresh=7), self.record("new-child", fresh=8)])
        result = self.collect(after, opencode_session_before=before, opencode_resumed=True)
        self.assertEqual(result["input_tokens"], 65)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")

    def test_unverified_baseline_cannot_recount_history(self):
        for before in (None, self.capture(complete=False), self.capture(root_session_id="other")):
            result = self.collect(self.capture(), opencode_session_before=before, opencode_resumed=True)
            self.assertIsNone(result["input_tokens"])

    def test_incomplete_child_or_rewritten_history_remains_partial(self):
        result = self.collect(self.capture(complete=False))
        self.assertEqual(result["coverage"]["input_tokens"], "partial")
        before = self.capture()
        after = copy.deepcopy(before)
        after["records"][0]["tokens"]["input"] = 30
        result = self.collect(after, opencode_session_before=before, opencode_resumed=True)
        self.assertEqual(result["coverage"]["input_tokens"], "partial")

    def test_output_missing_keeps_input_complete_and_cache_missing_does_not_invent_zero(self):
        result = self.collect(self.capture([self.record(output=None)]))
        self.assertEqual(result["input_tokens"], 35)
        self.assertEqual(result["coverage"]["input_tokens"], "complete")
        self.assertIsNone(result["output_tokens"])
        result = self.collect(self.capture([self.record(cache={"read": 20})]))
        self.assertIsNone(result["input_tokens"])
        self.assertIsNone(result["cache_creation_input_tokens"])

    def test_paginated_api_collects_only_linked_sessions(self):
        def export(sid, parent=None):
            info = {"id": sid}
            if parent:
                info["parentID"] = parent
            return {"info": info, "messages": [{"type": "assistant", "id": "response", "finish": "stop",
                                                   "tokens": self.record()["tokens"]}, {"type": "idle"}]}

        responses = {
            "/api/experimental/session/root/export": export("root"),
            "/api/session?parentID=root&limit=100&order=asc": {"data": [{"id": "child", "parentID": "root"}], "cursor": {"next": "page2"}},
            "/api/session?parentID=root&limit=100&order=asc&cursor=page2": {"data": [], "cursor": {}},
            "/api/experimental/session/child/export": export("child", "root"),
            "/api/session?parentID=child&limit=100&order=asc": {"data": [], "cursor": {}},
        }
        paths = []

        def open_response(request, timeout):
            path = request.full_url.removeprefix("http://localhost:4096")
            paths.append(path)
            self.assertLessEqual(timeout, 5)
            return io.BytesIO(json.dumps(responses[path]).encode())

        with patch("agent_harness.opencode_sessions.build_opener") as opener:
            opener.return_value.open.side_effect = open_response
            captured = snapshot("http://localhost:4096", "root", {})
        self.assertTrue(captured["complete"])
        self.assertEqual(set(captured["sessions"]), {"root", "child"})
        self.assertEqual(len(captured["records"]), 2)
        self.assertEqual(set(paths), set(responses))

    def test_wrong_session_or_budget_exhaustion_is_not_complete(self):
        with patch("agent_harness.opencode_sessions.build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(json.dumps({"info": {"id": "wrong"}, "messages": []}).encode())
            result = snapshot("http://localhost:4096", "root", {}, api="v2", timeout=0)
        self.assertFalse(result["complete"])
        self.assertTrue(result["notes"])

    def test_url_and_api_validation(self):
        for url in ("file:///tmp/db", "http://user:password@localhost", "http://localhost?secret=x"):
            with self.assertRaises(ValueError):
                settings({}, {"opencode_metrics_url": url}, {})
        self.assertEqual(settings({}, {}, {}), (None, "auto"))
