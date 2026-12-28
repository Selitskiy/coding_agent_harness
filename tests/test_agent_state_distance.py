import csv
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional torch dependency not installed")
class DistanceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def values(self, items):
        return torch.tensor(items, dtype=torch.float64).reshape(-1, 1)

    def test_observation_speed_regression_stagnation_and_return(self):
        from agent_state_model.comparison import final_distance_series
        path = self.values([0, 2, 0, 0, 4])
        report = final_distance_series(path, provenance=[{"timestamp": t} for t in (1, 3, 8, 11, 12)],
                                       first_public_pass_seconds=27.)
        rows, summary = report["records"], report["summary"]
        self.assertEqual(rows[1]["velocity_per_second"], 1)
        self.assertEqual(rows[2]["distance_change"], 2)
        self.assertEqual(rows[2]["recurrence_observation"], 0)
        self.assertIsNone(rows[3]["recurrence_observation"])
        self.assertEqual(summary["recurrence_count"], 1)
        self.assertEqual(summary["regression_steps"], 1)
        self.assertEqual(summary["longest_stagnation_steps"], 2)
        self.assertEqual(summary["longest_stagnation_seconds"], 8)
        self.assertAlmostEqual(summary["mean_velocity_per_second"], 8/11)
        self.assertEqual(summary["first_public_pass_seconds"], 27.)
        result = final_distance_series(path, provenance=[{}, {"timestamp":2}, {"timestamp":1}, {}, {}])
        self.assertIsNone(result["summary"]["mean_velocity_per_second"])
        self.assertIsNone(result["summary"]["longest_stagnation_seconds"])
        self.assertEqual(result["summary"]["longest_stagnation_steps"], 2)

    def test_final_distance_uses_all_dimensions_and_original_path(self):
        from agent_state_model.comparison import final_distance_series
        h = torch.tensor([[0., 0., 0., 0.], [0., 0., 0., 4.], [3., 0., 0., 0.]])
        result = final_distance_series(h, "progress")
        self.assertEqual(result["space"], "original_hidden")
        self.assertEqual(result["reference_observation"], 2)
        self.assertEqual([r["position"] for r in result["records"]], [0., .5, 1.])
        self.assertEqual([r["distance"] for r in result["records"]], [3., 5., 0.])
        summary = result["summary"]
        self.assertEqual(summary["initial_distance"], 3.)
        self.assertEqual(summary["final_distance"], 0.)
        self.assertEqual(summary["maximum_distance"], 5.)
        self.assertEqual(summary["maximum_observation"], 1)
        self.assertEqual(summary["maximum_position"], .5)
        self.assertAlmostEqual(summary["mean_distance"], 8 / 3)
        self.assertEqual(summary["total_path_length"], 9.)
        self.assertAlmostEqual(summary["path_efficiency"], 1 / 3)

    def test_final_singleton_constant_closed_and_straight_paths(self):
        from agent_state_model.comparison import final_distance_series
        for items in ([5], [5, 5, 5]):
            result = final_distance_series(self.values(items))
            self.assertEqual(result["summary"]["total_path_length"], 0.)
            self.assertIsNone(result["summary"]["path_efficiency"])
            self.assertEqual(result["summary"]["maximum_observation"], 0)
            self.assertEqual(result["records"][0]["progress"], 0.)
            json.dumps(result, allow_nan=False)
        for items, efficiency in (([2, 5, 2], 0.), ([2, 3, 4], 1.)):
            result = final_distance_series(self.values(items))
            self.assertEqual(result["summary"]["path_efficiency"], efficiency)
        with self.assertRaisesRegex(ValueError, "finite"):
            final_distance_series(self.values([1, float("nan")]))
        with self.assertRaisesRegex(ValueError, "time-axis"):
            final_distance_series(self.values([1]), "index")

    def test_dtw_preserves_one_to_many_and_many_to_one_matches(self):
        from agent_state_model.comparison import dtw_alignment, _dtw
        a, b = self.values([0, 1, 2, 2]), self.values([0, 1, 1, 1, 2])
        result = dtw_alignment(a, b)
        self.assertEqual(result["pairs"], [(0, 0), (1, 1), (1, 2), (1, 3), (2, 4), (3, 4)])
        self.assertEqual(result["distances"], [0.] * 6)
        self.assertEqual(result["mean_distance"], _dtw(a, b))

    def test_dtw_path_covers_sampled_inputs_and_retains_original_indices(self):
        from agent_state_model.comparison import dtw_alignment
        a, b = self.values(range(13)), self.values(range(29))
        result = dtw_alignment(a, b, max_points=5)
        pairs = result["pairs"]
        self.assertEqual(pairs[0], (0, 0))
        self.assertEqual(pairs[-1], (12, 28))
        self.assertEqual({i for i, _ in pairs}, set(result["a_indices"]))
        self.assertEqual({j for _, j in pairs}, set(result["b_indices"]))
        ia, ib = result["a_indices"], result["b_indices"]
        local = [(ia.index(i), ib.index(j)) for i, j in pairs]
        self.assertTrue(all((ii - i, jj - j) in {(1, 1), (1, 0), (0, 1)}
                            for (i, j), (ii, jj) in zip(local, local[1:])))
        self.assertEqual(result["mean_distance"], sum(result["distances"]) / len(pairs))
        self.assertEqual(tuple(result["costs"].shape), (5, 5))

    def test_progress_interpolation_matches_identical_continuous_paths(self):
        from agent_state_model.comparison import distance_series
        result = distance_series(self.values([0, 2]), self.values([0, 1, 2]), points=5)
        self.assertEqual([r["distance"] for r in result["records"]], [0.] * 5)
        r = result["records"][1]
        self.assertEqual((r["a_lower"], r["a_upper"], r["a_weight"]), (0, 1, .25))
        self.assertEqual((r["b_lower"], r["b_upper"], r["b_weight"]), (0, 1, .5))
        self.assertEqual(result["records"][-1]["a_lower"], 1)

    def test_single_state_and_all_hidden_dimensions(self):
        from agent_state_model.comparison import distance_series, dtw_alignment
        result = distance_series(self.values([3]), self.values([1, 3, 5]), points=5)
        self.assertEqual([r["distance"] for r in result["records"]], [2., 1., 0., 1., 2.])
        self.assertTrue(all(r["a_lower"] == r["a_upper"] == 0 for r in result["records"]))
        dtw = dtw_alignment(self.values([3]), self.values([1, 3, 5]))
        self.assertEqual(dtw["pairs"], [(0, 0), (0, 1), (0, 2)])
        a, b = torch.zeros(2, 4), torch.zeros(3, 4)
        b[:, 3] = 5
        result = distance_series(a, b, points=5)
        self.assertEqual([r["distance"] for r in result["records"]], [5.] * 5)

    def test_index_stops_at_common_range_and_reports_actual_endpoints_separately(self):
        from agent_state_model.comparison import distance_series
        result = distance_series(self.values([0, 1]), self.values([0, 2, 10]), "index")
        self.assertEqual([r["distance"] for r in result["records"]], [0., 1.])
        self.assertEqual(result["summary"]["curve_end_distance"], 1.)
        self.assertEqual(result["summary"]["final_state_euclidean"], 9.)

    def test_invalid_inputs_are_rejected(self):
        from agent_state_model.comparison import distance_series, dtw_alignment
        a = self.values([0, 1])
        for bad in (torch.zeros(0, 1), torch.ones(2, 1, dtype=torch.long), self.values([float("nan")])):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "finite floating-point"):
                    dtw_alignment(a, bad)
        with self.assertRaisesRegex(ValueError, "same hidden dimension"):
            dtw_alignment(a, torch.ones(2, 3))
        with self.assertRaisesRegex(ValueError, "at least 2"):
            distance_series(a, a, points=1)
        with self.assertRaisesRegex(ValueError, "at least 2"):
            dtw_alignment(a, a, max_points=1)


@unittest.skipIf(torch is None, "optional torch dependency not installed")
class DistanceRenderingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.states = self.root / "states.pt"
        self.rows = [self.row("a", [0, 1, 2, 2]), self.row("b", [0, 1, 1, 1, 2])]
        self.save(self.rows)

    def row(self, name, values):
        return {"run_id": name, "group_id": name, "h": torch.tensor(values, dtype=torch.float32).reshape(-1, 1),
                "prediction_error": torch.zeros(len(values) - 1),
                "provenance": [{"role": "assistant", "source": "stdout.txt", "line": i + 10} for i in range(len(values))],
                "metadata": {"aggregation": {"version": 1, "mode": "identity"}}}

    def save(self, rows):
        torch.save({"schema_version": 1, "checkpoint_sha256": "example", "trajectories": rows}, self.states)

    def payload(self, output):
        return json.loads(re.search(r'<script id="trajectory-data" type="application/json">(.*?)</script>',
                                    output.read_text(), re.S).group(1))

    def interaction_payloads(self):
        from agent_state_model.visualization import visualize_states
        for mode, rows, options in (
            ("dtw", self.rows, {}),
            ("dtw", [self.row("a", range(8)), self.row("b", range(14))], {"dtw_max_points": 3}),
            ("progress", self.rows, {"distance_points": 7}),
            ("index", self.rows, {}),
            ("final", [self.row("a", range(13))], {"time_axis": "progress"}),
        ):
            self.save(rows)
            output = self.root / "interaction.html"
            visualize_states(self.states, output, distance_alignment=mode, max_points=7, **options)
            yield self.payload(output)

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly not installed")
    def test_final_default_csv_json_and_truncated_source_links(self):
        from agent_state_model.visualization import visualize_states
        row = self.row("one", [1, 5, 3, 0])
        row["metadata"]["truncated"] = True
        row["provenance"][1]["code_changes"] = [
            {"confidence": "heuristic", "paths": ["src/a.cpp"], "result": {"source": "stdout.txt", "line": 11}}]
        self.save([self.rows[0], row])
        (self.root / "one").mkdir()
        (self.root / "one/stdout.txt").touch()
        output = self.root / "final.html"
        result = visualize_states(self.states, output, run_ids=["one"], max_points=2, results_dir=self.root)
        self.assertEqual(result["distance"]["alignment"], "final")
        self.assertEqual(result["distance"]["positions"], 4)
        self.assertEqual(result["distance"]["run_ids"], ["one"])
        self.assertEqual(result["distance"]["truncated"], [True])
        self.assertIn("Distance to final exported state", output.read_text())
        self.assertNotIn("Distance pair:", output.read_text())
        payload = self.payload(output)
        self.assertEqual(len(payload["highlights"]), 4)
        self.assertEqual(len(payload["runs"][0]["points"]), 2)
        self.assertFalse(payload["runs"][0]["label"].startswith("A: "))
        extra = payload["runs"][0]["extra_points"]["1"]
        self.assertEqual(extra["code_changes"][0]["paths"], ["src/a.cpp"])
        self.assertEqual(extra["source_href"], "one/stdout.txt")
        metadata = json.loads(output.with_suffix(".json").read_text())["distance"]
        self.assertEqual(metadata["records"], payload["distance"]["records"])
        self.assertEqual(metadata["summary"]["maximum_observation"], 1)
        with output.with_suffix(".distance.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([float(r["distance"]) for r in rows], [1., 5., 3., 0.])
        self.assertEqual([int(r["position"]) for r in rows], list(range(4)))
        self.assertEqual(rows[1]["reference_observation"], "3")
        self.assertEqual(rows[1]["line"], "11")
        self.assertEqual(rows[1]["truncated"], "True")
        self.assertEqual(float(rows[1]["total_path_length"]), 9.)
        visualize_states(self.states, output, run_ids=["one"], distance_alignment="none")
        self.assertFalse(output.with_suffix(".distance.csv").exists())
        self.assertIsNone(self.payload(output)["distance"])

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly not installed")
    def test_final_cli_selection_and_three_runs_default(self):
        from agent_state_model.cli import parser
        from agent_state_model.visualization import visualize_states
        args = parser().parse_args(["visualize", "--run", "a", "--distance-alignment", "final"])
        self.assertEqual(args.distance_alignment, "final")
        output = self.root / "selection.html"
        with self.assertRaisesRegex(ValueError, "exactly one"):
            visualize_states(self.states, output, distance_alignment="final")
        self.save(self.rows + [self.row("c", [0])])
        self.assertIsNone(visualize_states(self.states, output)["distance"])
        self.save([self.row("c", [0])])
        result = visualize_states(self.states, output)
        self.assertEqual(result["distance"]["alignment"], "final")
        self.assertIsNone(result["distance"]["summary"]["path_efficiency"])

    @unittest.skipUnless(importlib.util.find_spec("plotly") and shutil.which("node"), "optional Plotly and Node.js needed for JS interaction checks")
    def test_javascript_distance_selection_contract(self):
        from agent_state_model.dashboard import DASHBOARD_SCRIPT
        from agent_state_model.visualization import _CLICK_SCRIPT
        harness = Path(__file__).with_name("agent_state_distance_interaction.js")
        script = ("const input=JSON.parse(require('fs').readFileSync(0,'utf8'));"
                  "const check=require(process.argv[1]);"
                  "process.stdout.write(JSON.stringify(check(input.script,input.payload)));")
        for payload in self.interaction_payloads():
            source = _CLICK_SCRIPT + (DASHBOARD_SCRIPT if payload.get("diagnostics") else "")
            result = subprocess.run([shutil.which("node"), "-e", script, str(harness)],
                                    input=json.dumps({"script": source, "payload": payload}),
                                    text=True, capture_output=True, check=True)
            self.assertTrue(json.loads(result.stdout)["passed"])

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly not installed")
    def test_dtw_html_csv_and_json_preserve_all_pairs_and_undisplayed_sources(self):
        from agent_state_model.visualization import visualize_states
        from agent_state_model.comparison import compare_states
        output = self.root / "dtw.html"
        result = visualize_states(self.states, output, distance_alignment="dtw", max_points=2)
        payload = self.payload(output)
        distance = payload["distance"]
        self.assertTrue(payload["runs"][0]["label"].startswith("A: "))
        self.assertTrue(payload["runs"][1]["label"].startswith("B: "))
        pairs = [(r["a_lower"], r["b_lower"]) for r in distance["records"]]
        self.assertEqual(pairs, [(0, 0), (1, 1), (1, 2), (1, 3), (2, 4), (3, 4)])
        self.assertEqual(len(payload["runs"][0]["points"]), 2)
        self.assertEqual(payload["runs"][0]["extra_points"]["1"]["line"], 11)
        self.assertEqual(distance["heatmap"]["a_indices"], list(range(4)))
        self.assertEqual(len(payload["highlights"]), 5)
        self.assertEqual(result["distance"]["dtw_mean_euclidean"], compare_states(self.states, "a", "b")["dtw_mean_euclidean"])
        self.assertIn("distance_heatmap", output.read_text())
        self.assertIn("not sampled for DTW", output.read_text())
        with output.with_suffix(".distance.csv").open() as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), len(pairs))
        self.assertEqual((records[2]["a_lower"], records[2]["b_lower"]), ("1", "2"))
        self.assertEqual(records[2]["a_lower_line"], "11")
        self.assertEqual(records[2]["b_lower_line"], "12")
        metadata = json.loads(output.with_suffix(".json").read_text())["distance"]
        self.assertEqual(metadata["matched_pairs"], [list(p) for p in pairs])
        self.assertEqual(metadata["unsampled_counts"], [0, 0])
        with output.with_suffix(".csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 9)

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly not installed")
    def test_sampling_is_independent_of_display_and_unsampled_points_have_no_match(self):
        from agent_state_model.visualization import visualize_states
        self.save([self.row("a", range(8)), self.row("b", range(14))])
        output = self.root / "sampled.html"
        result = visualize_states(self.states, output, distance_alignment="dtw", max_points=7, dtw_max_points=3)
        self.assertEqual(result["distance"]["aligned_lengths"], [3, 3])
        self.assertEqual(result["distance"]["unsampled_counts"], [5, 11])
        distance = self.payload(output)["distance"]
        self.assertEqual({r["a_lower"] for r in distance["records"]}, {0, 4, 7})
        self.assertEqual({r["b_lower"] for r in distance["records"]}, {0, 6, 13})

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly not installed")
    def test_default_progress_interpolation_none_and_selection_validation(self):
        from agent_state_model.visualization import visualize_states
        output = self.root / "report.html"
        result = visualize_states(self.states, output, distance_points=7)
        self.assertEqual(result["distance"]["alignment"], "progress")
        self.assertEqual(result["distance"]["positions"], 7)
        self.assertEqual(self.payload(output)["distance"]["interpolation"], "linear_in_hidden_space")
        self.assertEqual(len(self.payload(output)["highlights"]), 4)
        visualize_states(self.states, output, distance_alignment="none")
        self.assertIsNone(self.payload(output)["distance"])
        self.assertFalse(output.with_suffix(".distance.csv").exists())
        self.save(self.rows[:1])
        with self.assertRaisesRegex(ValueError, "exactly two"):
            visualize_states(self.states, output, distance_alignment="dtw")
        self.rows[1]["metadata"]["aggregation"]["mode"] = "none"
        self.save(self.rows)
        with self.assertRaisesRegex(ValueError, "matching aggregation"):
            visualize_states(self.states, output)

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly not installed")
    def test_pair_labels_remain_escaped_in_distance_views(self):
        from agent_state_model.visualization import visualize_states
        attack = '</script><script>alert("bad")</script>'
        self.rows[0]["run_id"] = attack
        self.save(self.rows)
        for mode in ("progress", "dtw", "index"):
            output = self.root / f"{mode}.html"
            visualize_states(self.states, output, distance_alignment=mode)
            self.assertNotIn(attack, output.read_text())
            self.assertEqual(self.payload(output)["distance"]["run_ids"][0], attack)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "optional Matplotlib not installed")
    def test_static_dtw_formats_progress_and_singleton_heatmap(self):
        from agent_state_model.visualization import visualize_states
        for suffix, signature in (("png", b"\x89PNG"), ("svg", b"<?xml"), ("pdf", b"%PDF")):
            output = self.root / f"dtw.{suffix}"
            visualize_states(self.states, output, distance_alignment="dtw", dpi=45)
            self.assertTrue(output.read_bytes().startswith(signature))
        self.save([self.row("a", [1]), self.row("b", [0, 1, 2])])
        for mode in ("dtw", "progress", "index"):
            output = self.root / f"singleton-{mode}.png"
            visualize_states(self.states, output, distance_alignment=mode, dpi=45)
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
