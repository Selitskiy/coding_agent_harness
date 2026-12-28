import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_state_model.cli import main, parser
from agent_state_model.experiment_report import generate_report

try:
    import torch
except ImportError:
    torch = None


class ExperimentReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.page = self.root / "report.html"
        self.opts = ["report", "--results-dir", str(self.root), "--output", str(self.page)]

    def run_fixture(self, name, pair, seconds, *, success=True):
        folder = self.root / name
        folder.mkdir()
        entry = {"pair": pair, "position": 1, "variant": "configured", "group": "abc",
                 "run_dir": str(folder), "initial_prompt_sha256": "123"}
        progress = {"first_public_pass_seconds": 5, "elapsed_seconds": 5, "source_changed": True,
                    "repeated_commands": 2, "repeated_errors": {"compiler_error": 1}, "measurements": {},
                    "seconds_since_improvement": 0}
        private = {"status": "passed"} if success else {"status": "failed", "failure_category": "capture_failure"}
        data = {"task_status": "passed" if success else "failed", "status": "completed", "duration_seconds": seconds,
                "prompt_comparison": entry, "model": "<script>alert(7)</script>",
                "attempts": [{"timeout_scope": "invocation", "public_progress": progress}],
                "public_progress": progress, "validation": {"status": "passed"}, "holdout_validation": private,
                "timings": {"inference_invocations": 1, "invocations": 2, "inference_seconds": 3}}
        (folder / "metadata.json").write_text(json.dumps(data))
        (folder / "prompt-comparison.json").write_text(json.dumps({"runs": [entry]}))
        return folder

    def read(self):
        return json.loads(self.page.with_suffix(".json").read_text())

    def test_group_uses_completed_runs_once_and_summarizes_only_observed_values(self):
        self.run_fixture("z", 1, 10)
        self.run_fixture("a", 2, 30, success=False)
        self.run_fixture("incomplete", 3, 40).joinpath("prompt-comparison.json").unlink()
        generate_report(parser().parse_args(self.opts + ["--group", "abc"]))
        data = self.read()
        self.assertEqual([row["run_id"] for row in data["runs"]], ["z", "a"])
        self.assertEqual(data["runs"][0]["invocation_timeouts"], 1)
        group = data["variants"]["configured"]
        self.assertEqual(group["private"]["pass_rate"], .5)
        self.assertEqual(group["failures"], {"capture_failure": 1})
        self.assertEqual(group["statistics"]["duration_seconds"], {"n":2, "median":20, "q1":15, "q3":25})
        self.assertIsNone(group["statistics"]["inference_seconds"])
        html = self.page.read_text()
        self.assertNotIn("<script>alert(7)", html)
        self.assertIn("compiler_error", html)
        self.assertIn("capture_failure", html)

    def test_watcher_publishes_empty_then_final_and_survives_unavailable_model(self):
        done = self.root / "finished"
        def finish(seconds):
            self.assertTrue(self.read()["watching"])
            self.assertIn("Waiting for the first result", self.page.read_text())
            self.run_fixture("one", 1, 3)
            done.write_text("1")
        with patch("agent_state_model.experiment_report.time.sleep", side_effect=finish):
            status = main(self.opts + ["--group", "abc", "--watch-until", str(done),
                                       "--checkpoint", str(self.root / "missing.pt")])
        self.assertEqual(status, 1)
        self.assertFalse(self.read()["watching"])
        self.assertEqual(len(self.read()["runs"]), 1)
        self.assertIn("State analysis unavailable", self.page.read_text())
        self.assertNotIn('http-equiv="refresh"', self.page.read_text())

    @unittest.skipIf(torch is None, "optional torch dependency")
    def test_watch_refresh_uses_fresh_imports_and_retries_on_completion(self):
        done, states = self.root / "finished", self.root / "states.pt"
        self.run_fixture("one", 1, 3)
        def finish(seconds):
            self.assertTrue(self.read()["watching"])
            self.assertIsNotNone(self.read()["state_error"])
            torch.save({"schema_version": 1, "checkpoint_sha256": "abc",
                        "trajectories": [{"run_id": "one", "h": torch.tensor([[0.], [1.]])}]}, states)
            done.touch()
        with patch("agent_state_model.experiment_report.time.sleep", side_effect=finish), \
             patch("agent_state_model.experiment_report._trajectories", side_effect=ImportError("stale module")):
            status = main(self.opts + ["--group", "abc", "--watch-until", str(done),
                                       "--states", str(states), "--diagnostics", "none"])
        self.assertEqual(status, 0)
        self.assertIsNone(self.read()["state_error"])
        self.assertEqual(self.read()["runs"][0]["trajectories"][0]["observations"], 2)

    @unittest.skipIf(torch is None, "optional torch dependency")
    def test_selected_states_and_separate_segments(self):
        directory = self.run_fixture("z", 1, 10)
        states = self.root / "states.pt"
        torch.save({"schema_version":1, "checkpoint_sha256":"abc",
                    "trajectories":[{"run_id":name, "group_id":group,
                                     "h":torch.tensor([[0.], [1.], [0.]])}
                                    for name,group in (("z","z"),("z#segment-2","z"),("other","other"))]}, states)
        generate_report(parser().parse_args(self.opts + ["--comparison", str(directory / "prompt-comparison.json"),
                                                         "--states", str(states)]))
        data = self.read()
        self.assertEqual(data["states"]["checkpoint_sha256"], "abc")
        self.assertEqual(len(data["runs"][0]["trajectories"]), 2)
        self.assertIsNone(data["variants"]["configured"]["statistics"]["path_efficiency"])
        self.assertEqual(self.page.read_text().count("<polyline"), 4)
        self.assertIn("Cumulative path efficiency", self.page.read_text())
        if data["states"]["dashboards"]:
            pages = [self.root / p["dashboard"] for p in data["runs"][0]["trajectories"]]
            self.assertEqual(len(set(pages)), 2)
            for page in pages:
                self.assertTrue(page.is_file())
                self.assertIn(page.name, self.page.read_text())
                self.assertEqual(json.loads(page.with_suffix(".json").read_text())["fit_observations"], 6)
        self.assertFalse((directory / "message_fragments").exists())

    def test_report_never_overwrites_input(self):
        folder = self.run_fixture("one", 1, 5)
        with self.assertRaisesRegex(ValueError, "preserves"):
            generate_report(parser().parse_args(self.opts + ["--run", "one", "--output", str(folder / "metadata.html")]))
