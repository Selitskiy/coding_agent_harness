import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.transcripts import preserve_transcript


class TranscriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.run = self.root / "run"
        self.run.mkdir()

    def write(self, path, events):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
        return path

    def meta(self, sid, parent=None):
        payload = {"id": sid, "source": "exec"}
        if parent:
            payload["source"] = {"subagent": {"thread_spawn": {"parent_thread_id": parent}}}
        return {"type": "session_meta", "payload": payload}

    def test_claude_default_home_and_nested_children(self):
        source = self.home / ".claude/projects/project/session-1.jsonl"
        self.write(source, [{"type": "assistant", "message": {"id": "m1"}}])
        child = self.write(source.with_suffix("") / "subagents/agent-one.jsonl", [{"type": "user"}])
        target = preserve_transcript("claude", "session-1", {"HOME": str(self.home)}, self.run)
        self.assertEqual(target.read_bytes(), source.read_bytes())
        self.assertEqual((target.with_suffix("") / "subagents" / child.name).read_bytes(), child.read_bytes())
        self.assertEqual(target.stat().st_mode & 0o777, 0o600)
        self.assertEqual(target.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual((target.with_suffix("") / "subagents").stat().st_mode & 0o777, 0o700)

    def test_claude_config_override(self):
        config = self.root / "alternate"
        source = self.write(config / "projects/p/session-2.jsonl", [{"type": "assistant"}])
        target = preserve_transcript("claude", "session-2", {"CLAUDE_CONFIG_DIR": str(config)}, self.run)
        self.assertEqual(target.name, source.name)

    def test_codex_descendants_use_first_metadata_not_inherited_history(self):
        config = self.root / "codex"
        store = config / "sessions/2026/11/09"
        source = self.write(store / "rollout-root-id.jsonl", [self.meta("root-id")])
        child = self.write(store / "rollout-child-id.jsonl", [
            self.meta("child-id", "root-id"), self.meta("root-id")])
        grandchild = self.write(store / "rollout-grandchild-id.jsonl", [
            self.meta("grandchild-id", "child-id"), self.meta("unrelated")])
        self.write(store / "rollout-other.jsonl", [self.meta("other", "unrelated"), self.meta("root-id")])
        target = preserve_transcript("codex", "root-id", {"CODEX_HOME": str(config)}, self.run)
        self.assertEqual(target.read_bytes(), source.read_bytes())
        children = target.with_suffix("") / "subagents"
        self.assertEqual({p.name for p in children.iterdir()}, {child.name, grandchild.name})
        self.assertEqual((children / child.name).read_bytes(), child.read_bytes())

    def test_missing_invalid_unsupported_do_not_create_telemetry(self):
        for kind, sid in (("codex", "absent"), ("claude", None), ("claude", "../escape"),
                          ("claude", "*"), ("generic", "session"), ("claude", "..")):
            with self.subTest(kind=kind, session=sid):
                self.assertIsNone(preserve_transcript(kind, sid, {"HOME": str(self.home)}, self.run))
        self.assertFalse((self.run / "telemetry").exists())

    def test_codex_filename_is_not_enough_to_match(self):
        config = self.root / "codex"
        self.write(config / "sessions/rollout-wanted.jsonl", [self.meta("another")])
        self.assertIsNone(preserve_transcript("codex", "wanted", {"CODEX_HOME": str(config)}, self.run))

    def test_symlink_outside_source_store_is_not_copied(self):
        outside = self.write(self.root / "outside.jsonl", [{"type": "assistant"}])
        store = self.home / ".claude/projects/project"
        store.mkdir(parents=True)
        (store / "session.jsonl").symlink_to(outside)
        self.assertIsNone(preserve_transcript("claude", "session", {"HOME": str(self.home)}, self.run))
        (store / "session.jsonl").unlink()
        store.rmdir()
        store.symlink_to(outside.parent, target_is_directory=True)
        self.assertIsNone(preserve_transcript("claude", "outside", {"HOME": str(self.home)}, self.run))

    def test_destination_symlink_is_rejected(self):
        source = self.home / ".claude/projects/project/session.jsonl"
        self.write(source, [{"type": "assistant"}])
        outside = self.root / "outside"
        outside.mkdir()
        (self.run / "telemetry").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(OSError):
            preserve_transcript("claude", "session", {"HOME": str(self.home)}, self.run)
        self.assertEqual(list(outside.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
