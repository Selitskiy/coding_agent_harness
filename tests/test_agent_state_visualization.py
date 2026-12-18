import csv
import importlib.util
import json
from html.parser import HTMLParser
from pathlib import Path
import re
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional torch dependency not installed")
class VisualizationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.states = self.root / "states.pt"

    def row(self, run_id, values, errors=None):
        h = torch.tensor(values, dtype=torch.float32)
        return {"run_id": run_id, "group_id": run_id, "h": h,
                "prediction_error": torch.arange(len(h) - 1, dtype=torch.float32) if errors is None else errors,
                "provenance": [{"role": "prompt" if i == 0 else "assistant", "source": "stdout.txt",
                                "line": i + 1} for i in range(len(h))],
                "metadata": {"adapter_kind": "codex", "model": "example-model"}}

    def save(self, rows):
        torch.save({"schema_version": 1, "checkpoint_sha256": "example-checkpoint", "trajectories": rows}, self.states)
        return self.states

    def test_shared_projection_preserves_low_dimensional_geometry(self):
        from agent_state_model.visualization import fit_shared_pca
        rows = [self.row("a", [[0, 0, 0], [1, 2, 0], [4, 0, 1]]),
                self.row("b", [[4, 0, 1], [1, -1, 3]])]
        pca = fit_shared_pca(rows)
        values = torch.cat([r["h"] for r in rows]).double()
        projected = (values - pca["mean"]) @ pca["components"]
        self.assertEqual(pca["fit_observations"], 5)
        self.assertTrue(torch.allclose(projected[2], projected[3]))
        self.assertTrue(torch.allclose(torch.cdist(values, values), torch.cdist(projected, projected), atol=1e-7))
        self.assertAlmostEqual(float(pca["explained_variance_ratio"].sum()), 1.)
        self.assertTrue(torch.allclose(projected.mean(0), torch.zeros(3, dtype=torch.float64), atol=1e-12))

    def test_sampling_retains_endpoints_and_large_error_peak(self):
        from agent_state_model.visualization import display_indices
        error = torch.zeros(99)
        error[36] = 1000
        selected = display_indices(100, 10, error)
        self.assertEqual(selected[0], 0)
        self.assertEqual(selected[-1], 99)
        self.assertIn(37, selected)
        self.assertLessEqual(len(selected), 10)
        self.assertEqual(selected, sorted(set(selected)))
        self.assertEqual(display_indices(1, 2), [0])
        with self.assertRaisesRegex(ValueError, "at least 2"):
            display_indices(4, 1)

    def test_low_rank_and_constant_inputs_have_finite_projection(self):
        from agent_state_model.visualization import fit_shared_pca
        for values in ([[2.]], [[2.], [2.], [2.]]):
            row = self.row("constant", values)
            pca = fit_shared_pca([row])
            xy = (row["h"].double() - pca["mean"]) @ pca["components"]
            self.assertTrue(torch.isfinite(xy).all())
            self.assertEqual(tuple(xy.shape), (len(values), 3))
            self.assertEqual(float(xy.abs().sum()), 0.)
            self.assertEqual(float(pca["explained_variance_ratio"].sum()), 0.)

    def test_selection_and_invalid_exports(self):
        from agent_state_model.visualization import load_trajectories
        a, b = self.row("a", [[0, 0], [1, 2]]), self.row("b", [[2, 3], [4, 5]])
        self.save([a, b])
        _, selected = load_trajectories(self.states, ["b", "b"])
        self.assertEqual([r["run_id"] for r in selected], ["b"])
        with self.assertRaisesRegex(ValueError, "absent"):
            load_trajectories(self.states, ["missing"])
        for rows, message in (([a, a], "Duplicate"),
                              ([a, self.row("b", [[0], [1]])], "same hidden dimension"),
                              ([self.row("bad", [[float("nan")], [1]])], "finite"),
                              ([{**a, "prediction_error": torch.zeros(2)}], "prediction_error")):
            with self.subTest(message=message):
                self.save(rows)
                with self.assertRaisesRegex(ValueError, message):
                    load_trajectories(self.states)

    def test_source_links_are_relative_and_cannot_escape_results(self):
        from agent_state_model.visualization import _source_href
        results = self.root / "results"
        source = results / "run" / "stdout.txt"
        source.parent.mkdir(parents=True)
        source.write_text("source")
        output = self.root / "plots" / "report.html"
        self.assertEqual(_source_href(results, "run", "stdout.txt", output), "../results/run/stdout.txt")
        self.assertIsNone(_source_href(results, "../run", "stdout.txt", output))
        self.assertIsNone(_source_href(results, "run", "/etc/passwd", output))
        link = source.parent / "external.txt"
        link.symlink_to(self.root / "outside.txt")
        (self.root / "outside.txt").write_text("outside")
        self.assertIsNone(_source_href(results, "run", "external.txt", output))

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly not installed")
    def test_html_is_self_contained_and_preserves_observation_provenance(self):
        from agent_state_model.visualization import visualize_states
        row = self.row("a", [[0, 0], [1, 2], [2, 4], [4, 3]], torch.tensor([.1, .9, .2]))
        row["provenance"][2]["additional_lines"] = [15, 18]
        change = {"confidence": "heuristic", "paths": ["src/kernel.cpp"],
                  "request": {"source": "stdout.txt", "line": 15},
                  "result": {"source": "continue-1/stdout.txt", "line": 18}}
        row["provenance"][2].update(aggregation="code-change", end_reason="code_change",
                                     members=[{"line": 3}, {"line": 15}, {"line": 18}], code_changes=[change])
        row["metadata"]["truncated"] = True
        source = self.root / "results" / "a" / "stdout.txt"
        source.parent.mkdir(parents=True)
        source.write_text("source")
        self.save([row])
        output = self.root / "report.html"
        result = visualize_states(self.states, output, results_dir=self.root / "results", time_axis="progress")
        text = output.read_text()
        match = re.search(r'<script id="trajectory-data" type="application/json">(.*?)</script>', text, re.S)
        payload = json.loads(match.group(1))
        point = payload["runs"][0]["points"][2]
        self.assertEqual(point["observation"], 2)
        self.assertAlmostEqual(point["prediction_mse"], .9)
        self.assertEqual(point["line"], 3)
        self.assertEqual(point["additional_lines"], [15, 18])
        self.assertEqual(point["aggregation"], "code-change")
        self.assertEqual(point["end_reason"], "code_change")
        self.assertEqual(point["member_count"], 3)
        self.assertEqual(point["code_changes"], [change])
        self.assertEqual(point["timeline_x"], 2 / 3)
        self.assertIsNone(payload["runs"][0]["points"][0]["prediction_mse"])
        self.assertTrue(point["source_href"].endswith("results/a/stdout.txt"))
        self.assertIn("plotly_click", text)
        self.assertIn("Plotly.restyle", text)
        class Scripts(HTMLParser):
            external = []
            def handle_starttag(self, tag, attrs):
                if tag == "script":
                    self.external.extend(v for k, v in attrs if k == "src")
        parsed = Scripts()
        parsed.feed(text)
        self.assertEqual(parsed.external, [])
        self.assertEqual(result["observations"], 4)
        manifest = json.loads(output.with_suffix(".json").read_text())
        self.assertTrue(manifest["runs"][0]["truncated"])
        with output.with_suffix(".csv").open() as stream:
            csv_rows = list(csv.DictReader(stream))
        self.assertEqual(len(csv_rows), 4)
        self.assertEqual(csv_rows[0]["prediction_mse"], "")
        self.assertEqual(csv_rows[2]["aggregation"], "code-change")
        self.assertEqual(json.loads(csv_rows[2]["code_changes"]), [change])

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly not installed")
    def test_html_escapes_untrusted_labels_and_csv_retains_unsampled_states(self):
        from agent_state_model.visualization import visualize_states
        run_id = '</script><script>alert("injected")</script>'
        row = self.row(run_id, [[float(i), float(i % 3)] for i in range(20)])
        self.save([row])
        output = self.root / "safe.html"
        visualize_states(self.states, output, max_points=4)
        text = output.read_text()
        self.assertNotIn(run_id, text)
        payload = json.loads(re.search(r'<script id="trajectory-data" type="application/json">(.*?)</script>', text, re.S).group(1))
        self.assertEqual(payload["runs"][0]["run_id"], run_id)
        self.assertLessEqual(len(payload["runs"][0]["points"]), 4)
        manifest = json.loads(output.with_suffix(".json").read_text())
        self.assertEqual(manifest["fit_observations"], 20)
        with output.with_suffix(".csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 20)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "optional Matplotlib not installed")
    def test_static_pca_endpoints_share_a_start_and_stay_above_both_paths(self):
        from matplotlib.figure import Figure
        from agent_state_model.visualization import _draw_pca_endpoints

        start = {"coordinates": [0, 0, 0]}
        rows = [{"color": color, "points": [start, {"coordinates": end}]}
                for color, end in (("red", [1, 2, 3]), ("blue", [2, 1, 3]))]
        for dimensions, projection in ((2, None), (3, "3d")):
            with self.subTest(dimensions=dimensions):
                axis = Figure().add_subplot(projection=projection)
                path, = axis.plot(*[[0, 1]] * dimensions)
                self.assertTrue(_draw_pca_endpoints(axis, rows, dimensions))
                markers = axis.lines[1:]
                self.assertEqual([m.get_marker() for m in markers], ["o", "D", "D"])
                self.assertEqual([m.get_markerfacecolor() for m in markers], ["white", "red", "blue"])
                for marker in markers:
                    self.assertEqual(marker.get_markeredgecolor(), "black")
                    self.assertGreater(marker.get_zorder(), path.get_zorder())
                    self.assertTrue(marker.get_path_effects())

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "optional Matplotlib not installed")
    def test_static_formats_render_without_a_display(self):
        from agent_state_model.visualization import visualize_states
        self.save([self.row("a", [[0, 1], [1, 0], [3, 4]])])
        for suffix, signature in (("png", b"\x89PNG"), ("svg", b"<?xml"), ("pdf", b"%PDF")):
            with self.subTest(format=suffix):
                output = self.root / f"static.{suffix}"
                visualize_states(self.states, output, dpi=50)
                self.assertTrue(output.read_bytes().startswith(signature))


if __name__ == "__main__":
    unittest.main()
