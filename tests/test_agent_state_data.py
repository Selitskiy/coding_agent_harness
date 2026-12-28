import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from agent_state_model.data import boundaries, discover, read_run


class StateDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "experiment"
        self.run.mkdir()
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("Port the kernel")

    def write(self, path, events):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(e) + "\n" for e in events))

    def metadata(self, kind="claude", **extra):
        return {"adapter_kind": kind, "status": "completed", "run_dir": str(self.run), "prompt_file": str(self.prompt),
                "prompt_sha256": hashlib.sha256(self.prompt.read_bytes()).hexdigest(), **extra}

    def save(self, meta):
        (self.run / "metadata.json").write_text(json.dumps(meta))

    def assistant(self, identity="a", text="Inspect the kernel", session="s"):
        return {"type": "assistant", "sessionId": session,
                "message": {"id": identity, "content": [{"type": "text", "text": text}]}}

    def test_fragment_times_use_last_event_and_never_enter_text(self):
        self.save(self.metadata(created_utc="2026-12-22T19:00:00+00:00", public_progress={"first_public_pass_seconds": 24}))
        self.write(self.run / "stdout.txt", [
            dict(self.assistant(), timestamp="2026-12-22T19:00:01Z"),
            dict(self.assistant(text="Compile"), timestamp="2026-12-22T19:00:04Z")])
        row, = read_run(self.run)
        self.assertEqual(row.provenance[1]["timestamp"] - row.provenance[0]["timestamp"], 4)
        self.assertEqual(row.metadata["first_public_pass_seconds"], 24)
        self.assertNotIn("2026-12", str(row.texts))

    def test_transcript_precedence_fragment_merge_and_continuation_dedup(self):
        transcript = self.run / "telemetry" / "s.jsonl"
        user = {"type": "user", "sessionId": "s", "uuid": "u", "message": {"content": self.prompt.read_text()}}
        first, fragment = self.assistant(), self.assistant(text="Then compile")
        self.write(transcript, [user, first, fragment, fragment])
        self.write(self.run / "stdout.txt", [self.assistant(text="Duplicate stream")])
        child = self.run / "continue-1"
        self.write(child / "telemetry" / "s.jsonl", [user, first, fragment, self.assistant("b", "Verify")])
        initial = self.metadata(transcript_file=str(transcript))
        final = self.metadata(run_dir=str(child), transcript_file=str(child / "telemetry" / "s.jsonl"))
        self.save(self.metadata(attempts=[initial, final]))
        trajectory, = read_run(self.run)
        self.assertEqual(len(trajectory.texts), 3)
        self.assertEqual(trajectory.texts[1].count("Then compile"), 1)
        self.assertNotIn("Duplicate stream", "".join(trajectory.texts))
        self.assertEqual(trajectory.metadata["session_ids"], ["s"])

    def test_changed_prompt_is_recovered_from_history(self):
        meta = self.metadata()
        self.prompt.write_text("A new task")
        self.write(self.run / "stdout.txt", [
            {"type": "user", "uuid": "u", "message": {"content": "The original task"}}, self.assistant()])
        self.save(meta)
        trajectory, = read_run(self.run)
        self.assertIn("The original task", trajectory.texts[0])
        self.assertNotIn("A new task", trajectory.texts[0])
        self.assertEqual(trajectory.metadata["prompt_source"], "logged_user_context")

    def test_codex_uses_canonical_events_without_echoes_or_replacement_history(self):
        def response(ordinal, payload):
            return {"type": "response_item", "ordinal": ordinal, "payload": payload}
        self.write(self.run / "stdout.txt", [
            {"type": "session_meta", "payload": {"id": "s"}},
            response(1, {"type": "message", "role": "user", "content": [{"type": "input_text", "text": self.prompt.read_text()}]}),
            {"type": "event_msg", "payload": {"type": "agent_message", "message": "duplicate"}},
            response(2, {"type": "function_call", "call_id": "c", "name": "shell", "arguments": "make"}),
            response(3, {"type": "function_call_output", "call_id": "c", "output": "compiled"}),
            {"type": "compacted", "payload": {"message": "summary", "replacement_history": ["old transcript"]}},
            response(4, {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]})])
        self.save(self.metadata("codex"))
        row, = read_run(self.run)
        text = "\n".join(row.texts)
        for wanted in ("shell", "make", "compiled", "summary", "Done"):
            self.assertIn(wanted, text)
        self.assertNotIn("duplicate", text)
        self.assertNotIn("old transcript", text)

    def test_codex_cli_and_opencode_steps(self):
        for kind, records in (
            ("codex", [{"type": "thread.started", "thread_id": "s"},
                       {"type": "item.completed", "item": {"type": "agent_message", "id": "a", "text": "Done"}}]),
            ("opencode", [{"type": "step_start", "sessionID": "s", "part": {"id": "step"}},
                          {"type": "tool_use", "sessionID": "s", "part": {"tool": "bash", "state": {
                              "status": "completed", "input": {"command": "make"}, "output": "Done"}}}])):
            with self.subTest(kind=kind):
                self.write(self.run / "stdout.txt", records)
                self.save(self.metadata(kind))
                row, = read_run(self.run)
                self.assertIn("Done", row.texts[-1])
                self.assertEqual(row.metadata["session_ids"], ["s"])

    def test_fresh_session_resets_trajectory_but_preserves_split_group(self):
        self.write(self.run / "stdout.txt", [self.assistant(session="s1")])
        child = self.run / "continue-1"
        self.write(child / "stdout.txt", [self.assistant(session="s2")])
        self.save(self.metadata(attempts=[self.metadata(), self.metadata(run_dir=str(child))]))
        rows = read_run(self.run)
        self.assertEqual(len(rows), 2)
        self.assertEqual({r.group_id for r in rows}, {self.run.name})
        self.assertEqual([r.metadata["session_ids"] for r in rows], [["s1"], ["s2"]])

    def test_session_events_stay_with_their_own_validation(self):
        child = self.run / "continue-1"
        self.write(self.run / "stdout.txt", [self.assistant(session="s1")])
        self.write(child / "stdout.txt", [self.assistant(session="s2")])
        first = self.metadata(created_utc=1700000000, finished_utc=1700000010, status="timeout",
                              validation={"status":"failed", "duration_seconds":1})
        last = self.metadata(run_dir=str(child), created_utc=1700000020, finished_utc=1700000030,
                             validation={"status":"passed", "duration_seconds":2})
        self.save(self.metadata(attempts=[first, last], public_progress={"first_public_pass_seconds":34}))
        before, after = read_run(self.run)
        self.assertEqual([e["kind"] for e in before.metadata["timeline"]], ["timeout","public"])
        self.assertEqual([e["kind"] for e in after.metadata["timeline"]], ["continuation","public","finished"])
        self.assertIsNone(before.metadata["first_public_pass_seconds"])
        self.assertEqual(after.metadata["first_public_pass_seconds"], 34)

    def test_missing_continuation_is_not_silently_stitched(self):
        self.write(self.run / "stdout.txt", [self.assistant()])
        self.save(self.metadata(attempts=[self.metadata(), self.metadata(run_dir=str(self.run / 'continue-1'))]))
        with self.assertRaisesRegex(ValueError, "trajectory with gaps"):
            read_run(self.run)

    def test_discovery_excludes_nested_metadata_and_latest_symlink(self):
        self.save(self.metadata())
        (self.run / "validation").mkdir()
        (self.run / "validation" / "metadata.json").write_text("{}")
        (self.root / "latest").symlink_to(self.run, target_is_directory=True)
        self.assertEqual(discover(self.root), [self.run])

    def test_missing_and_partial_boundaries_remain_unknown(self):
        row = boundaries({"metrics": {"lines_added": 10, "coverage": {"lines_added": "partial"}},
                          "status": "completed"}, "x", None)
        self.assertTrue(all(v is None for v in row["cf"] + row["c0"] + row["r0"] + row["rf"]))
        row = boundaries({"validation": {"status": "failed", "exit_code": 1}, "task_status": "failed"}, "x", None)
        self.assertEqual(row["rf"][0], 0.)
        self.assertEqual(row["rf"][-2], 1.)

    def test_custom_boundaries_require_finite_values_and_consistent_shapes(self):
        schema = {"code_features": ["lines"], "result_features": ["error"], "runs": {"x": {"cf": [float("nan")]}}}
        with self.assertRaisesRegex(ValueError, "finite"):
            boundaries({}, "x", schema)
        schema["runs"]["x"] = {"cf": [12], "r0": [None]}
        row = boundaries({}, "x", schema)
        self.assertEqual(row["cf"], [12])
        self.assertEqual(row["c0"], [None])

    def test_tool_results_cannot_be_mistaken_for_a_missing_prompt(self):
        meta = self.metadata()
        self.prompt.unlink()
        self.save(meta)
        self.write(self.run / "stdout.txt", [
            {"type": "user", "uuid": "u", "message": {"content": [{"type": "tool_result", "content": "Compiler output"}]}},
            self.assistant()])
        with self.assertRaisesRegex(ValueError, "missing historical prompt"):
            read_run(self.run)

    def test_active_runs_are_not_snapshotted_as_finished_trajectories(self):
        self.save(self.metadata(status="running"))
        self.write(self.run / "stdout.txt", [self.assistant()])
        with self.assertRaisesRegex(ValueError, "still active"):
            read_run(self.run)

    def test_provider_retries_inside_a_continuation_keep_their_full_path(self):
        child = self.run / "continue-1"
        retry = child / "retry-1"
        self.write(self.run / "stdout.txt", [self.assistant("a", "Initial")])
        self.write(child / "stdout.txt", [self.assistant("b", "Continuation")])
        self.write(retry / "stdout.txt", [self.assistant("c", "Retry")])
        before_retry = self.metadata(run_dir=str(child))
        after_retry = self.metadata(run_dir=str(retry))
        continuation = {**after_retry, "provider_attempts": [before_retry, after_retry]}
        self.save(self.metadata(attempts=[self.metadata(), continuation]))
        row, = read_run(self.run)
        self.assertEqual(len(row.texts), 4)
        self.assertIn("Retry", row.texts[-1])


if __name__ == "__main__":
    unittest.main()
