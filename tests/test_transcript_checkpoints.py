import json
import os
import tempfile
import unittest
from pathlib import Path

from agent_harness.metrics import collect_metrics
from agent_harness.transcripts import checkpoint_transcripts, preserve_transcript


class TranscriptCheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.home = self.root / "codex"
        self.store = self.home / "sessions/2026/11/29"
        self.store.mkdir(parents=True)
        self.run = self.root / "run"
        self.run.mkdir()
        self.env = {"CODEX_HOME": str(self.home)}
        self.source = self.store / "rollout-root.jsonl"
        self.append(self.source, self.meta("root"), self.response("root", "old", 100))
        self.stdout = self.run / "stdout.txt"
        self.stdout.write_text("")

    def meta(self, identity, parent=None):
        source = {"subagent": {"thread_spawn": {"parent_thread_id": parent}}} if parent else "exec"
        return {"type": "session_meta", "payload": {"id": identity, "source": source}}

    def response(self, owner, identity, tokens=5):
        return {"type": "token_usage_record", "payload": {
            "thread_id": owner, "response_id": identity, "usage": {"input_tokens": tokens, "output_tokens": 1}}}

    def append(self, path, *events):
        with path.open("a") as stream:
            for event in events:
                stream.write(json.dumps(event) + "\n")

    def checkpoint(self):
        return checkpoint_transcripts("codex", "root", self.env, self.run)

    def preserve(self, checkpoint):
        return preserve_transcript("codex", "root", self.env, self.run, checkpoint=checkpoint)

    def collect(self, path, checkpoint):
        return collect_metrics("codex", "jsonl", self.stdout, "completed", transcript_path=path,
                               response_ids_before={tuple(identity) for identity in checkpoint["response_ids"]},
                               codex_usage_before=checkpoint.get("token_usage_before"), codex_resumed=True)

    def counter(self, usage):
        return {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": usage}}}

    def cli_usage(self, usage):
        self.stdout.write_text(json.dumps({"type": "thread.started", "thread_id": "root"}) + "\n"
                               + json.dumps({"type": "turn.completed", "usage": usage}) + "\n")

    def test_session_cumulative_cli_totals_reconcile_against_checkpoint(self):
        before = {"input_tokens": 123969325, "output_tokens": 639512,
                  "cached_input_tokens": 121575744, "cache_write_input_tokens": 2368832}
        after = {"input_tokens": 129889789, "output_tokens": 691371,
                 "cached_input_tokens": 127302528, "cache_write_input_tokens": 2561344}
        delta = {key: after[key] - before[key] for key in before}
        self.append(self.source, self.counter(before))
        checkpoint = self.checkpoint()
        self.assertEqual(checkpoint["token_usage_before"], before)
        event = self.response("root", "new")
        event["payload"]["usage"] = delta
        self.append(self.source, event, self.counter(after))
        self.cli_usage(after)
        metrics = self.collect(self.preserve(checkpoint), checkpoint)
        self.assertEqual(metrics["input_tokens"], 5920464)
        self.assertEqual(metrics["output_tokens"], 51859)
        self.assertEqual(metrics["cache_read_input_tokens"], 5726784)
        self.assertEqual(metrics["cache_creation_input_tokens"], 192512)
        self.assertEqual(metrics["codex_cli_token_usage_scope"], "session_cumulative_delta")
        for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            self.assertEqual(metrics["coverage"][key], "complete")
        self.assertEqual(metrics["coverage"]["llm_calls"], "partial")

    def test_genuine_mismatch_remains_partial(self):
        self.append(self.source, self.counter({"input_tokens": 100, "output_tokens": 1}))
        checkpoint = self.checkpoint()
        self.append(self.source, self.response("root", "new", 7))
        self.cli_usage({"input_tokens": 108, "output_tokens": 2})
        metrics = self.collect(self.preserve(checkpoint), checkpoint)
        self.assertEqual(metrics["input_tokens"], 7)
        self.assertEqual(metrics["coverage"]["input_tokens"], "partial")
        self.assertTrue(any("differs from" in note for note in metrics["notes"]))

    def test_invocation_scoped_cli_usage_still_matches_directly(self):
        self.append(self.source, self.counter({"input_tokens": 100, "output_tokens": 1}))
        checkpoint = self.checkpoint()
        self.append(self.source, self.response("root", "new", 7))
        self.cli_usage({"input_tokens": 7, "output_tokens": 1})
        metrics = self.collect(self.preserve(checkpoint), checkpoint)
        self.assertEqual(metrics["input_tokens"], 7)
        self.assertEqual(metrics["coverage"]["input_tokens"], "complete")
        self.assertEqual(metrics["codex_cli_token_usage_scope"], "invocation")

    def test_counter_delta_is_used_when_response_records_are_missing(self):
        before = {"input_tokens": 100, "output_tokens": 1}
        after = {"input_tokens": 107, "output_tokens": 2}
        self.append(self.source, self.counter(before))
        checkpoint = self.checkpoint()
        self.append(self.source, self.counter(after))
        self.cli_usage(after)
        metrics = self.collect(self.preserve(checkpoint), checkpoint)
        self.assertEqual(metrics["input_tokens"], 7)
        self.assertEqual(metrics["output_tokens"], 1)
        self.assertEqual(metrics["coverage"]["input_tokens"], "complete")
        self.assertIsNone(metrics["llm_calls"])

    def test_unknown_resume_boundary_does_not_add_cumulative_history(self):
        self.cli_usage({"input_tokens": 107, "output_tokens": 2})
        metrics = collect_metrics("codex", "jsonl", self.stdout, "completed", codex_resumed=True)
        self.assertIsNone(metrics["input_tokens"])
        self.assertIsNone(metrics["output_tokens"])
        self.assertTrue(any("no verified resume baseline" in note for note in metrics["notes"]))

    def test_decreasing_counters_cannot_produce_negative_token_totals(self):
        self.append(self.source, self.counter({"input_tokens": 100, "output_tokens": 10}))
        checkpoint = self.checkpoint()
        self.append(self.source, self.counter({"input_tokens": 7, "output_tokens": 1}))
        self.cli_usage({"input_tokens": 7, "output_tokens": 1})
        metrics = self.collect(self.preserve(checkpoint), checkpoint)
        self.assertIsNone(metrics["input_tokens"])
        self.assertIsNone(metrics["output_tokens"])
        self.assertTrue(any("could not be reconciled" in note for note in metrics["notes"]))

    def test_delta_counts_new_response_once_and_preserves_private_checkpoint(self):
        checkpoint = self.checkpoint()
        new = self.response("root", "new", 7)
        self.append(self.source, self.response("root", "old", 100), new, new)
        preserved = self.preserve(checkpoint)
        metrics = self.collect(preserved, checkpoint)
        self.assertEqual(metrics["llm_calls"], 1)
        self.assertEqual(metrics["input_tokens"], 7)
        self.assertEqual(metrics["output_tokens"], 1)
        self.assertEqual(metrics["coverage"]["llm_calls"], "partial")
        events = [json.loads(line) for line in preserved.read_text().splitlines()]
        self.assertTrue(events[0]["harness_context"])
        self.assertEqual(events[0]["payload"]["id"], "root")
        checkpoint_file = self.run / "telemetry/checkpoint.json"
        self.assertEqual(checkpoint_file.stat().st_mode & 0o777, 0o600)
        self.assertEqual(preserved.stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads(checkpoint_file.read_text())["session_id"], "root")

    def test_multiple_checkpoints_never_recount_previous_invocations(self):
        counts = []
        inputs = []
        for index in range(3):
            checkpoint = self.checkpoint()
            self.append(self.source, self.response("root", f"new-{index}", index + 1))
            metrics = self.collect(self.preserve(checkpoint), checkpoint)
            counts.append(metrics["llm_calls"])
            inputs.append(metrics["input_tokens"])
        self.assertEqual(counts, [1, 1, 1])
        self.assertEqual(inputs, [1, 2, 3])

    def test_child_deltas_and_thread_scoped_response_ids(self):
        child = self.store / "rollout-child.jsonl"
        self.append(child, self.meta("child", "root"), self.response("child", "old-child", 200))
        checkpoint = self.checkpoint()
        self.append(self.source, self.response("root", "same-id", 5))
        self.append(child, self.response("child", "same-id", 7))
        metrics = self.collect(self.preserve(checkpoint), checkpoint)
        self.assertEqual(metrics["llm_calls"], 2)
        self.assertEqual(metrics["input_tokens"], 12)
        self.assertEqual(metrics["subagents"], 1)
        self.assertEqual(metrics["subagent_ids"], ["child"])

    def test_new_child_history_does_not_recount_inherited_root_usage(self):
        checkpoint = self.checkpoint()
        child = self.store / "rollout-child.jsonl"
        self.append(child, self.meta("child", "root"), self.meta("root"),
                    self.response("root", "old", 100), self.response("child", "new-child", 7))
        metrics = self.collect(self.preserve(checkpoint), checkpoint)
        self.assertEqual(metrics["llm_calls"], 1)
        self.assertEqual(metrics["input_tokens"], 7)
        self.assertEqual(metrics["subagent_ids"], ["child"])

    def test_inactive_existing_children_are_not_copied_into_delta(self):
        child = self.store / "rollout-child.jsonl"
        self.append(child, self.meta("child", "root"), self.response("child", "old-child", 200))
        checkpoint = self.checkpoint()
        self.append(self.source, self.response("root", "new"))
        preserved = self.preserve(checkpoint)
        self.assertFalse((preserved.with_suffix("") / "subagents").exists())
        self.assertEqual(self.collect(preserved, checkpoint)["llm_calls"], 1)

    def test_partial_line_before_checkpoint_is_captured_when_completed(self):
        event = (json.dumps(self.response("root", "partial", 7)) + "\n").encode()
        offset = self.source.stat().st_size
        with self.source.open("ab") as stream:
            stream.write(event[:25])
        checkpoint = self.checkpoint()
        self.assertEqual(checkpoint["files"][str(self.source)]["offset"], offset)
        with self.source.open("ab") as stream:
            stream.write(event[25:])
        metrics = self.collect(self.preserve(checkpoint), checkpoint)
        self.assertEqual(metrics["llm_calls"], 1)
        self.assertEqual(metrics["input_tokens"], 7)

    def test_partial_final_line_preserves_partial_coverage(self):
        checkpoint = self.checkpoint()
        self.append(self.source, self.response("root", "new"))
        with self.source.open("ab") as stream:
            stream.write(b'{"type":"token_usage_record"')
        metrics = self.collect(self.preserve(checkpoint), checkpoint)
        self.assertEqual(metrics["llm_calls"], 1)
        self.assertEqual(metrics["coverage"]["input_tokens"], "partial")
        self.assertTrue(any("truncated telemetry" in note for note in metrics["notes"]))

    def test_rewritten_truncated_and_replaced_transcripts_are_rejected(self):
        for change in ("rewrite", "truncate", "replace"):
            with self.subTest(change=change):
                original = self.source.read_bytes()
                checkpoint = self.checkpoint()
                if change == "rewrite":
                    self.source.write_bytes(original.replace(b'"old"', b'"NEW"'))
                elif change == "truncate":
                    self.source.write_bytes(original.splitlines(keepends=True)[0])
                else:
                    replacement = self.store / "replacement.jsonl"
                    replacement.write_bytes(original)
                    os.replace(replacement, self.source)
                with self.assertRaisesRegex(OSError, "rewritten|truncated|replaced"):
                    self.preserve(checkpoint)
                self.assertFalse((self.run / "telemetry" / self.source.name).exists())
                self.source.write_bytes(original)

    def test_missing_root_or_child_cannot_be_treated_as_empty_history(self):
        child = self.store / "rollout-child.jsonl"
        self.append(child, self.meta("child", "root"))
        checkpoint = self.checkpoint()
        child.unlink()
        with self.assertRaisesRegex(OSError, "disappeared"):
            self.preserve(checkpoint)
        self.source.unlink()
        self.assertIsNone(self.preserve(checkpoint))
        self.assertIsNone(self.checkpoint())

    def test_checkpoint_for_other_agent_is_not_used(self):
        self.assertIsNone(checkpoint_transcripts("claude", "root", self.env, self.run))
        checkpoint = self.checkpoint()
        checkpoint["session_id"] = "different-thread"
        with self.assertRaisesRegex(OSError, "identity changed"):
            self.preserve(checkpoint)


if __name__ == "__main__":
    unittest.main()
