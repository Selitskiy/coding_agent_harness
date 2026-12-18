import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_state_model.data import Trajectory, read_run
from agent_state_model.fragments import new_preparation, write_message_fragments

try:
    import torch
except ImportError:
    torch = None


class FragmentWriterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "experiment"
        self.run.mkdir()

    def trajectory(self, run_id="experiment", texts=None):
        texts = texts or ["[prompt]\nPort the kernel", '[assistant]\nInspect α\n"quoted" text', "[tool]\nbuild failed"]
        return Trajectory(run_id, "experiment", texts,
                          [{"role": "prompt" if i == 0 else "assistant", "source": "stdout.txt",
                            "line": i + 1, "additional_lines": [8] if i == 1 else []}
                           for i in range(len(texts))], {}, {"adapter_kind": "claude"})

    def records(self, descriptor):
        return [json.loads(line) for line in Path(descriptor["file"]).read_text().splitlines()]

    def test_exact_text_provenance_and_hashes_are_preserved(self):
        trajectory = self.trajectory()
        preparation = new_preparation()
        result = write_message_fragments(self.run, [trajectory], [3], preparation, {"kind": "hash", "dimension": 16})
        records = self.records(result)
        self.assertEqual([r["text"] for r in records], trajectory.texts)
        self.assertEqual([r["provenance"] for r in records], trajectory.provenance)
        self.assertEqual([r["observation_index"] for r in records], [0, 1, 2])
        self.assertTrue(all(r["preparation_id"] == preparation["id"] for r in records))
        for record in records:
            self.assertEqual(record["text_sha256"], hashlib.sha256(record["text"].encode()).hexdigest())
        self.assertEqual(result["sha256"], hashlib.sha256(Path(result["file"]).read_bytes()).hexdigest())
        manifest = json.loads(Path(result["manifest_file"]).read_text())
        self.assertEqual(manifest["preparation"], preparation)
        self.assertEqual(manifest["embedding"]["dimension"], 16)
        source = Path(__file__).resolve().parent.parent / "agent_state_model" / "data.py"
        self.assertEqual(preparation["producer_sha256"]["data.py"], hashlib.sha256(source.read_bytes()).hexdigest())

    def test_every_preparation_creates_new_files_and_removes_previous_subfolders(self):
        first = write_message_fragments(self.run, [self.trajectory()], [3], new_preparation(), {})
        archive = self.run / "message_fragments"
        incomplete = archive / "interrupted-export"
        incomplete.mkdir()
        (incomplete / ".fragments.jsonl.tmp").write_text("incomplete")
        outside = self.root / "other-run"
        outside.mkdir()
        marker = outside / "keep.txt"
        marker.write_text("preserve")
        (archive / "old-link").symlink_to(outside, target_is_directory=True)
        source = self.run / "stdout.txt"
        source.write_text("original log")
        second = write_message_fragments(self.run, [self.trajectory(texts=["[prompt]\nNew", "[assistant]\nChanged"])],
                                         [2], new_preparation(), {})
        self.assertNotEqual(first["preparation_id"], second["preparation_id"])
        self.assertNotEqual(first["file"], second["file"])
        self.assertFalse(Path(first["file"]).parent.exists())
        self.assertFalse(incomplete.exists())
        self.assertFalse((archive / "old-link").is_symlink())
        self.assertEqual(marker.read_text(), "preserve")
        self.assertEqual(source.read_text(), "original log")
        self.assertEqual([p.name for p in archive.iterdir() if p.is_dir()], [second["preparation_id"]])
        self.assertEqual(self.records(second)[1]["text"], "[assistant]\nChanged")

    def test_segments_reset_indices_and_manifest_maps_each_to_file_lines(self):
        a = self.trajectory()
        b = self.trajectory("experiment#segment-2", ["[prompt]\nRestart", "[assistant]\nContinue"])
        result = write_message_fragments(self.run, [a, b], [3, 2], new_preparation(), {})
        rows = self.records(result)
        self.assertEqual([r["observation_index"] for r in rows], [0, 1, 2, 0, 1])
        self.assertEqual(result["trajectories"][0]["first_line"], 1)
        self.assertEqual(result["trajectories"][1]["first_line"], 4)
        self.assertEqual(rows[3]["run_id"], "experiment#segment-2")

    def test_full_text_is_saved_beyond_embedding_prefix(self):
        result = write_message_fragments(self.run, [self.trajectory()], [2], new_preparation(), {})
        rows = self.records(result)
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["included_in_dataset"] for r in rows], [True, True, False])
        self.assertEqual([r["embedding_index"] for r in rows], [0, 1, None])
        self.assertEqual(result["observations"], 3)
        self.assertEqual(result["embedded_observations"], 2)

    def test_generation_collision_and_symlink_do_not_overwrite_other_files(self):
        preparation = new_preparation()
        first = write_message_fragments(self.run, [self.trajectory()], [3], preparation, {})
        original = Path(first["file"]).read_bytes()
        with self.assertRaises(FileExistsError):
            write_message_fragments(self.run, [self.trajectory()], [3], preparation, {})
        self.assertEqual(Path(first["file"]).read_bytes(), original)
        other = self.root / "other-run"
        other.mkdir()
        (other / "message_fragments").symlink_to(self.run / "message_fragments", target_is_directory=True)
        with self.assertRaisesRegex(OSError, "Unsafe"):
            write_message_fragments(other, [self.trajectory()], [3], new_preparation(), {})

    def test_failed_write_does_not_publish_a_partial_jsonl_file(self):
        first = write_message_fragments(self.run, [self.trajectory()], [3], new_preparation(), {})
        original = Path(first["file"]).read_bytes()
        preparation = new_preparation()
        with patch("agent_state_model.fragments.os.replace", side_effect=OSError("simulated failure")):
            with self.assertRaisesRegex(OSError, "simulated"):
                write_message_fragments(self.run, [self.trajectory()], [3], preparation, {})
        generation = self.run / "message_fragments" / preparation["id"]
        self.assertFalse((generation / "fragments.jsonl").exists())
        self.assertFalse((generation / "manifest.json").exists())
        self.assertEqual(Path(first["file"]).read_bytes(), original)
        self.assertTrue(Path(first["manifest_file"]).is_file())


@unittest.skipIf(torch is None, "optional torch dependency not installed")
class PrepareFragmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.results = self.root / "results"
        self.run = self.results / "experiment"
        self.run.mkdir(parents=True)
        prompt = self.root / "prompt.txt"
        prompt.write_text("Port the kernel")
        metadata = {"adapter_kind": "claude", "status": "completed", "run_dir": str(self.run),
                    "prompt_file": str(prompt), "prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest()}
        (self.run / "metadata.json").write_text(json.dumps(metadata))
        events = [{"type": "assistant", "sessionId": "session", "message": {
            "id": f"m{i}", "content": [{"type": "text", "text": f"Observation {i}"}]}}
            for i in range(4)]
        (self.run / "stdout.txt").write_text("".join(json.dumps(e) + "\n" for e in events))
        self.output = self.root / "output" / "dataset.pt"

    def prepare(self, *options):
        from agent_state_model.cli import parser, prepare
        args = parser().parse_args(["prepare", "--results-dir", str(self.results),
                                   "--code-boundary-source", "changes", "--result-boundary-source", "status",
                                   "--output", str(self.output), "--max-exchanges", "2", "--embedding-dim", "16", *options])
        with contextlib.redirect_stdout(io.StringIO()):
            return prepare(args)

    def test_saved_fragments_match_embedding_inputs_and_dataset_links(self):
        from agent_state_model.embeddings import HashEncoder
        summary = self.prepare()
        exported, = summary["fragment_exports"]
        rows = [json.loads(line) for line in Path(exported["file"]).read_text().splitlines()]
        dataset = torch.load(self.output, map_location="cpu", weights_only=True)
        sample, = dataset["samples"]
        self.assertEqual(len(rows), 5)
        self.assertEqual(sum(row["included_in_dataset"] for row in rows), 3)
        expected = HashEncoder(16).encode([r["text"] for r in rows if r["included_in_dataset"]])
        self.assertTrue(torch.equal(sample["x"], expected))
        link = sample["metadata"]["message_fragments"]
        self.assertEqual(link["file"], exported["file"])
        self.assertEqual(link["sha256"], exported["sha256"])
        self.assertEqual(link["first_line"], 1)
        self.assertEqual(dataset["preparation"], summary["preparation"])
        self.assertEqual(json.loads(self.output.with_suffix(".json").read_text())["fragment_exports"], summary["fragment_exports"])

    def test_all_modes_archive_the_exact_selected_embedding_inputs_and_configuration(self):
        from agent_state_model.embeddings import HashEncoder
        records = [{"type": "assistant", "sessionId": "s", "message": {"id": "a", "content": text}}
                   for text in ("Plan", "Inspect")]
        records.extend([
            {"type": "assistant", "sessionId": "s", "message": {"id": "b", "content": [
                {"type": "tool_use", "id": "call", "name": "Write", "input": {"file_path": "src/main.py", "content": "x"}}]}},
            {"type": "user", "sessionId": "s", "uuid": "result", "message": {"content": [
                {"type": "tool_result", "tool_use_id": "call", "content": "Created", "is_error": False}]}},
            {"type": "assistant", "sessionId": "s", "message": {"id": "tail", "content": "Verify"}},
        ])
        (self.run / "stdout.txt").write_text("".join(json.dumps(r) + "\n" for r in records))
        archive_paths = set()
        for mode, expected_length in (("none", 6), ("identity", 5), ("code-change", 3)):
            with self.subTest(mode=mode):
                summary = self.prepare("--aggregation", mode)
                exported, = summary["fragment_exports"]
                archive_paths.add(exported["file"])
                rows = [json.loads(line) for line in Path(exported["file"]).read_text().splitlines()]
                self.assertEqual(len(rows), expected_length)
                self.assertTrue(all(r["aggregation"]["mode"] == mode for r in rows))
                dataset = torch.load(self.output, map_location="cpu", weights_only=True)
                self.assertEqual(dataset["aggregation"], summary["aggregation"])
                sample, = dataset["samples"]
                expected = HashEncoder(16).encode([r["text"] for r in rows if r["included_in_dataset"]])
                self.assertTrue(torch.equal(sample["x"], expected))
                manifest = json.loads(Path(exported["manifest_file"]).read_text())
                self.assertEqual(manifest["trajectories"][0]["aggregation"], summary["aggregation"])
                self.assertEqual(sample["metadata"]["aggregation"], summary["aggregation"])
        self.assertEqual(len(archive_paths), 3)

    def test_prepare_regenerates_files_after_fragment_parser_changes(self):
        first = self.prepare()
        previous_file = Path(first["fragment_exports"][0]["file"])
        def changed_parser(root, override, **kwargs):
            trajectories = read_run(root, override, **kwargs)
            trajectories[0].texts.insert(1, "[context]\nNew parser boundary")
            trajectories[0].provenance.insert(1, {"role": "context", "source": "stdout.txt", "line": 1})
            return trajectories
        with patch("agent_state_model.cli.read_run", side_effect=changed_parser):
            second = self.prepare()
        self.assertNotEqual(first["preparation"]["id"], second["preparation"]["id"])
        latest = Path(second["fragment_exports"][0]["file"])
        rows = [json.loads(line) for line in latest.read_text().splitlines()]
        self.assertEqual(rows[1]["text"], "[context]\nNew parser boundary")
        self.assertEqual(len(rows), 6)
        self.assertFalse(previous_file.parent.exists())
        self.assertNotEqual(previous_file, latest)
        cached = torch.load(self.output, map_location="cpu", weights_only=True)
        self.assertEqual(cached["samples"][0]["metadata"]["message_fragments"]["file"], str(latest))


if __name__ == "__main__":
    unittest.main()
