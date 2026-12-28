import base64
import csv
import importlib.util
import json
from pathlib import Path
import re
import struct
import tempfile
import unittest

from agent_state_model.cli import parser
from agent_state_model.data import first_public_pass, read_run, recover_timeline, run_timeline
from agent_state_model.diagnostics import DiagnosticOptions

try:
    import torch
except ImportError:
    torch = None


class DashboardConfiguration(unittest.TestCase):
    def test_uses_controller_measurement_before_any_estimate(self):
        checks = [{"validation": {"status": "failed"}, "public_progress": {"elapsed_seconds": 5}},
                  {"validation": {"status": "passed"}, "public_progress": {"elapsed_seconds": 20}},
                  {"validation": {"status": "passed"}, "public_progress": {"elapsed_seconds": 30}}]
        self.assertEqual(first_public_pass({"attempts": checks}), 20)
        checks[1]["public_progress"]["first_public_pass_seconds"] = 19
        self.assertEqual(first_public_pass({"attempts": checks}), 19)
        self.assertEqual(first_public_pass({"attempts": checks, "public_progress": {"first_public_pass_seconds": 18}}), 18)
        self.assertIsNone(first_public_pass({"attempts": checks[:1]}))

    def test_options_and_validation(self):
        for command in ("report", "visualize"):
            args = parser().parse_args([command, "--run", "x", "--diagnostics", "all", "--velocity-window", "3",
                                        "--no-validation-markers", "--recurrence-window", "5"])
            options = DiagnosticOptions.from_args(args)
            self.assertEqual(options.velocity_window, 3)
            self.assertFalse(options.validation_markers)
            self.assertEqual(options.recurrence_window, 5)
        for key, value in (("velocity_window", 0), ("recurrence_window", 1), ("stagnation_min_steps", -1),
                           ("recurrence_threshold", float("nan")), ("recurrence_max_points", 1),
                           ("stagnation_min_seconds", float("inf"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                DiagnosticOptions(**{key:value})

    def test_harness_event_extraction(self):
        timeline = run_timeline({"duration_seconds": 90, "attempts": [
            {"finished_utc": 1700000010, "status": "timeout", "validation": {"status":"failed", "duration_seconds":2}},
            {"created_utc":1700000020, "finished_utc":1700000060, "public_progress":{"elapsed_seconds":75},
             "validation":{"status":"passed", "duration_seconds":10}}],
            "holdout_validation":{"status":"passed", "duration_seconds":4, "cases":["sensitive input"]}})
        self.assertEqual([e["kind"] for e in timeline], ["timeout","public","continuation","public","private","finished"])
        self.assertEqual(timeline[3]["run_seconds"], 75)
        self.assertTrue(timeline[3]["estimated"])
        self.assertEqual(timeline[4]["timestamp"], 1700000074)
        self.assertNotIn("sensitive input", json.dumps(timeline))
        self.assertEqual([e["kind"] for e in run_timeline({"validation":{"status":"not_run"}})], ["finished"])


@unittest.skipIf(torch is None, "optional torch dependency")
class TrajectoryDashboard(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "states.pt"
        self.output = self.root / "dashboard.html"
        self.row = {"run_id":"example", "h":torch.tensor([[0.], [2.], [0.], [0.], [4.]]),
                    "provenance":[{"timestamp":1700000000+t} for t in (0, 2, 7, 11, 12)],
                    "metadata":{"first_public_pass_seconds":31, "timeline":[
                        {"kind":"timeout","timestamp":1700000005},
                        {"kind":"public","status":"passed","timestamp":1700000015,"estimated":True},
                        {"kind":"finished","timestamp":1700000015,"estimated":True}]}}
        self.row["provenance"][2]["code_changes"] = [{"paths":["a.cpp"], "confidence":"heuristic",
                                                      "result":{"source":"log", "line":11}}]

    def render(self, **kwargs):
        from agent_state_model.visualization import visualize_states
        torch.save({"schema_version":1, "checkpoint_sha256":"abc", "trajectories":[self.row]}, self.path)
        visualize_states(self.path, self.output, results_dir=self.root, **kwargs)
        markup = self.output.read_text()
        return json.loads(re.search(r'<script id="trajectory-data" type="application/json">(.*?)</script>',
                                    markup, re.S).group(1))

    def legacy_row(self):
        root = self.root / "example"
        child = root / "continue-1"
        child.mkdir(parents=True)
        base = 1700000000
        metadata = {"status": "completed", "task_status": "passed", "adapter_kind": "claude",
                    "attempts": [
                        {"created_utc": base, "finished_utc": base+10,
                         "validation": {"status": "failed", "duration_seconds": 2}},
                        {"created_utc": base+15, "finished_utc": base+25,
                         "validation": {"status": "passed", "duration_seconds": 5}}],
                    "holdout_validation": {"status": "passed", "duration_seconds": 4}}
        (root / "metadata.json").write_text(json.dumps(metadata))
        for i, folder in enumerate((root, child)):
            entries = [{"type": role, "sessionId": "sess", "timestamp": base+15*i+j+1,
                        "message": {"id": f"{i}-{role}", "content": f"{role} fragment {j}"}}
                       for j, role in enumerate(("user", "assistant", "assistant"))]
            (folder / "stdout.txt").write_text("".join(json.dumps(e)+"\n" for e in entries))
        path, = read_run(root, aggregation="identity")
        for key in ("timeline", "duration_seconds", "task_status", "first_public_pass_seconds"):
            path.metadata.pop(key)
        for ref in path.provenance:
            ref.pop("timestamp")
            for m in ref.get("members", []):
                m.pop("timestamp")
        self.row = {"run_id": root.name, "metadata": path.metadata, "provenance": path.provenance,
                    "h": torch.arange(len(path.provenance), dtype=torch.float32)[:, None]}

    def test_legacy_recovery_verifies_all_references_before_applying(self):
        from copy import deepcopy
        self.legacy_row()
        for mismatch in ("session", "identity", "line", "role", "source", "timestamp"):
            row = deepcopy(self.row)
            row["provenance"][-1]["members"][-1][mismatch] = "wrong"
            recover_timeline(row, self.root)
            self.assertNotIn("timeline", row["metadata"])
            self.assertNotIn("timestamp", row["provenance"][0])
        recover_timeline(self.row, self.root)
        self.assertEqual([p["timestamp"]-1700000000 for p in self.row["provenance"]], [0,3,16,18])
        self.assertEqual(self.row["metadata"]["timing_source"], "matched_transcript")

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional plotly dependency")
    def test_legacy_first_pass_and_markers_in_html_csv_and_json(self):
        self.legacy_row()
        d = self.render(time_axis="elapsed")["distance"]
        self.assertEqual(d["time_axis"], "elapsed")
        self.assertEqual(d["summary"]["timed_steps"], 3)
        self.assertIsNone(d["summary"]["first_public_pass_seconds"])
        self.assertEqual(d["summary"]["first_public_pass_elapsed_seconds"], 30)
        self.assertTrue(d["summary"]["first_public_pass_elapsed_estimated"])
        self.assertIn("≈ 00:00:30 · from prompt", self.output.read_text())
        self.assertIn("Time to first passing validation", self.output.read_text())
        self.assertEqual(json.loads(self.output.with_suffix(".json").read_text())["distance"]["timing_source"],
                         "matched_transcript")
        with self.output.with_suffix(".distance.csv").open() as file:
            self.assertEqual(float(next(csv.DictReader(file))["first_public_pass_elapsed_seconds"]), 30)
        self.assertNotIn("timestamp", torch.load(self.path, weights_only=True)["trajectories"][0]["provenance"][0])
        hidden = self.render(options=DiagnosticOptions(validation_markers=False))["distance"]
        self.assertFalse(hidden["events"])
        self.assertEqual(hidden["summary"], d["summary"])

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "optional matplotlib dependency")
    def test_static_header_measured_and_estimated_clocks(self):
        from agent_state_model.visualization import visualize_states
        self.legacy_row()
        for value, expected in ((None, "≈ 00:00:30 · from prompt"), (38, "00:00:38 · clean run")):
            self.row["metadata"]["first_public_pass_seconds"] = value
            torch.save({"schema_version":1, "checkpoint_sha256":"abc", "trajectories":[self.row]}, self.path)
            image = self.output.with_suffix(".svg")
            visualize_states(self.path, image, results_dir=self.root, dpi=45)
            markup = image.read_text()
            self.assertIn("Time to first passing validation", markup)
            self.assertIn(expected, markup)
            for color in ("#08795e", "#c43f45", "#2563bc", "#8049ad"):
                self.assertRegex(markup, "stroke-dasharray:[^\"\n]*stroke: " + color)

    def test_overlapping_markers_and_truncated_prefix(self):
        from agent_state_model.comparison import trajectory_metrics
        from agent_state_model.dashboard import event_marks
        self.legacy_row()
        prefix = {**self.row, "metadata": {**self.row["metadata"], "truncated": True, "original_observations": 4},
                  "h": self.row["h"][:3], "provenance": self.row["provenance"][:3]}
        recover_timeline(prefix, self.root)
        d = trajectory_metrics(prefix)
        self.assertEqual([e["kind"] for e in d["events"]], ["public", "continuation"])
        self.assertIsNone(d["summary"]["first_public_pass_elapsed_seconds"])
        marks = list(event_marks(d))
        self.assertEqual([m[1] for m in marks], [1, 1])
        self.assertEqual([m[-2:] for m in marks], [(0., .5), (.5, 1.)])

    def test_metrics_and_thresholds(self):
        from agent_state_model.comparison import trajectory_metrics
        d = trajectory_metrics(self.row, "elapsed", DiagnosticOptions(velocity_window=2, stagnation_min_seconds=3))
        records = d["records"]
        self.assertEqual([r["position"] for r in records], [0,2,7,11,12])
        self.assertEqual([r["best_distance"] for r in records], [4,2,2,2,0])
        self.assertEqual([r["cumulative_efficiency"] for r in records], [None,1,0,0,.5])
        self.assertAlmostEqual(records[2]["median_velocity_per_second"], .7)
        self.assertEqual([r["high_velocity"] for r in records], [False,False,False,False,True])
        self.assertEqual(d["stalls"], [dict(start=1,end=3,steps=2,seconds=9,severity=2,paths=["a.cpp"])])
        self.assertEqual([e["observation"] for e in d["events"]], [1,4,4])
        self.assertTrue(d["events"][1]["after_last"])
        self.assertEqual(d["summary"]["first_public_pass_seconds"], 31)
        self.assertEqual(trajectory_metrics(self.row)["stalls"], [])
        self.row["metadata"]["truncated"] = True
        d = trajectory_metrics(self.row)
        self.assertEqual([e["kind"] for e in d["events"]], ["timeout"])
        self.assertIsNone(d["summary"]["first_public_pass_seconds"])
        self.assertFalse(trajectory_metrics(self.row, options=DiagnosticOptions(validation_markers=False))["events"])

    def test_missing_timing_and_duplicate_stamps(self):
        from agent_state_model.comparison import trajectory_metrics
        self.row["provenance"][2]["timestamp"] = 1700000002
        d = trajectory_metrics(self.row, "elapsed")
        self.assertIsNone(d["records"][2]["velocity_per_second"])
        self.assertIsNone(d["records"][2]["median_velocity_per_second"])
        del self.row["provenance"][2]["timestamp"]
        d = trajectory_metrics(self.row, "elapsed", DiagnosticOptions(stagnation_min_steps=2))
        self.assertEqual(d["time_axis"], "observation")
        self.assertEqual(d["stagnation_unit"], "steps")
        self.assertEqual(d["stalls"][0]["steps"], 2)
        self.assertIsNone(d["stalls"][0]["seconds"])
        self.assertIsNone(d["events"][0]["observation"])

    def test_recurrence_window_in_original_indices(self):
        from agent_state_model.comparison import final_distance_series
        h = torch.tensor([[0.],[2.],[6.],[.05],[.05],[10.]])
        self.assertEqual(final_distance_series(h)["records"][3]["recurrence_observation"], 0)
        for option in (DiagnosticOptions(recurrence_threshold=0), DiagnosticOptions(recurrence_window=2)):
            self.assertEqual(final_distance_series(h, options=option)["summary"]["recurrence_count"], 0)

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional plotly dependency")
    def test_sampled_heatmap_and_full_trajectory(self):
        self.row["provenance"][2]["members"] = [
            {"role":"assistant", "line":12, "source":"log", "tools":[{"tool":"Write", "input":"secret-value"}]}]
        payload = self.render(max_points=2, time_axis="elapsed", options=DiagnosticOptions(recurrence_max_points=3))
        d = payload["distance"]
        self.assertEqual(d["recurrence_indices"], [0,2,4])
        self.assertEqual(struct.unpack("<9d",base64.b64decode(payload["diagnostics"]["costs"])),
                         (0.,0.,4.,0.,0.,4.,4.,4.,0.))
        self.assertEqual(d["summary"]["recurrence_count"], 1)
        p = payload["runs"][0]["extra_points"]["2"]
        self.assertEqual(p["timeline_x"], 7)
        self.assertEqual(p["members"][0]["tools"], ["Write"])
        self.assertNotIn("secret-value", self.output.read_text())
        with self.output.with_suffix(".distance.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 5)
        self.assertEqual(float(rows[2]["cumulative_efficiency"]), 0.)
        self.assertEqual(json.loads(self.output.with_suffix(".json").read_text())["distance"]["events"],d["events"])
        self.assertNotIn("diagnostics", self.render(diagnostics="none"))

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional plotly dependency")
    def test_old_export_matches_only_verified_start_time(self):
        self.row["metadata"] = {}
        folder = self.root/"example"
        folder.mkdir()
        file = folder/"metadata.json"
        for delta in (0, 1):
            file.write_text(json.dumps({"created_utc":1700000000+delta, "finished_utc":1700000009,
                                        "task_status":"passed","validation":{"status":"passed","duration_seconds":2}}))
            d = self.render()["distance"]
            self.assertEqual(len(d["events"]), 2 if delta == 0 else 0)
        self.row["provenance"] = [{} for _ in self.row["h"]]
        p = self.render(time_axis="elapsed")
        self.assertEqual(p["diagnostics"]["speed"],"step_length")
        self.assertIn("Elapsed time unavailable", self.output.read_text())
