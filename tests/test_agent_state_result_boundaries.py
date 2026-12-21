import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from agent_harness.fastcalo_validation import check_capture, check_public_calls
from agent_state_model.data import read_run
from agent_state_model.result_boundaries import DEFAULT_REFERENCE, FastCaloResultBoundary

try:
    import torch
except ImportError:
    torch = None


class ResultBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "experiment"
        self.run.mkdir()
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("Port FastCalo to OpenMP")
        self.provider = FastCaloResultBoundary()
        self.cells = json.loads(DEFAULT_REFERENCE.read_text())["cells"]

    def capture(self, cells=None, directory=None, records=None, **options):
        directory = directory or self.run
        path = directory / "validation/fastcalo.test/omp-cells.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        token = "a" * 32
        cells = self.cells if cells is None else cells
        records = records if records is not None else [
            {"type": "capture_start", "schema_version": 1, "backend": "omp", "token": token},
            {"type": "cells", "call_index": 0, "calo_sample": 1, "pdg_id": 11, "nhits": 1220,
             "count": len(cells), "cells": cells},
            {"type": "capture_end", "token": token, "calls": 1, "returned_calls": 1},
        ]
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        report = check_capture(DEFAULT_REFERENCE, path, "omp", token, **options)
        return {"validation": {"numerical_validation": {
            "schema_version": 1, "kind": "fastcalo_cell_energy", "backends": {"omp": report}}}}

    def metadata(self, directory=None, **extra):
        return {"adapter_kind": "claude", "status": "completed", "run_dir": str(directory or self.run),
                "prompt_file": str(self.prompt), "prompt_sha256": hashlib.sha256(self.prompt.read_bytes()).hexdigest(),
                **extra}

    def messages(self, directory=None, session="s"):
        directory = directory or self.run
        directory.mkdir(parents=True, exist_ok=True)
        records = [{"type": "assistant", "sessionId": session,
                    "message": {"id": f"a{i}", "content": [{"type": "text", "text": f"Step {i}"}]}}
                   for i in range(3)]
        (directory / "stdout.txt").write_text("".join(json.dumps(r) + "\n" for r in records))

    def save(self, metadata):
        (self.run / "metadata.json").write_text(json.dumps(metadata))

    def report(self, terminal):
        return terminal["validation"]["numerical_validation"]["backends"]["omp"]

    def test_two_public_calls_retain_first_boundary_and_second_only_masks_it(self):
        second = DEFAULT_REFERENCE.with_name("fastcalo_reference_seed42_call2.json")
        token = "a" * 32
        baseline = self.capture()
        _, expected, _ = self.provider.load(baseline, self.run, self.run)
        path = Path(self.report(baseline)["capture_file"])
        start, first, end = map(json.loads, path.read_text().splitlines())
        start["schema_version"] = 2
        end.update(calls=2, returned_calls=2)
        other = dict(type="cells", call_index=1, calo_sample=2, pdg_id=11, nhits=4944,
                     count=79, cells=json.loads(second.read_text())["cells"])
        for row in (first, other):
            row.update(device_copy=True, target_submits=1, target_devices=[0],
                       offload_evidence="llvm-target-kernel-v18")
        for calls, rows in (([1, 2], [first, other]), ([2], [other])):
            path.write_text("".join(json.dumps(row) + "\n" for row in [start, *rows, end]))
            report = check_public_calls((DEFAULT_REFERENCE, second), path, "omp", token, 0, 0, calls)
            self.assertEqual(report["status"], "passed")
            baseline["validation"]["numerical_validation"]["backends"]["omp"] = report
            _, actual, source = self.provider.load(baseline, self.run, self.run)
            self.assertEqual(source["rf_available"], 1 in calls)
            self.assertEqual(actual, expected if 1 in calls else [None] * len(expected))

    def test_reference_order_and_complete_reordered_map(self):
        initial, final, source = self.provider.load(self.capture(list(reversed(self.cells))), self.run, self.run)
        self.assertEqual(self.provider.ids, sorted(c["cell_id"] for c in self.cells))
        self.assertEqual(len(initial), 94)
        self.assertEqual(final, initial)
        self.assertEqual(initial[46:92], [1.] * 46)
        self.assertEqual(initial[-2:], [0., 0.])
        self.assertEqual(source["configuration"]["r0_semantics"], "desired_reference_result")
        self.assertTrue(source["rf_available"])
        self.assertEqual(source["capture_file"], "validation/fastcalo.test/omp-cells.jsonl")

    def test_malformed_reference_is_rejected_and_reference_sort_is_canonical(self):
        reference = self.root / "reference.json"
        for value in ([], {}, {"cells": self.cells}):
            reference.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "schema fields"):
                FastCaloResultBoundary(reference)
        value = json.loads(DEFAULT_REFERENCE.read_text())
        value["cells"].reverse()
        reference.write_text(json.dumps(value))
        provider = FastCaloResultBoundary(reference)
        self.assertEqual(provider.ids, self.provider.ids)
        self.assertEqual(provider.features, self.provider.features)
        self.assertEqual(provider.initial, self.provider.initial)
        self.assertNotEqual(provider.config["reference_sha256"], self.provider.config["reference_sha256"])

    def test_failed_sparse_output_is_supervised_with_absent_cells_and_extras(self):
        seven = [{"cell_id": c["cell_id"], "energy": c["energy"] + 5} for c in self.cells[:7]]
        terminal = self.capture(seven + [{"cell_id": 123, "energy": -8.25}])
        self.assertEqual(self.report(terminal)["status"], "failed")
        _, final, source = self.provider.load(terminal, self.run, self.run)
        self.assertTrue(all(x is not None for x in final))
        self.assertEqual(final[:7], [c["energy"] for c in seven])
        self.assertEqual(final[7:46], [0.] * 39)
        self.assertEqual(final[46:92], [1.] * 7 + [0.] * 39)
        self.assertEqual(final[-2:], [1., 8.25])
        self.assertEqual(source["unexpected_cell_ids"], [123])
        self.assertEqual(source["validation_status"], "failed")

    def test_complete_empty_map_is_known_but_missing_output_is_unknown(self):
        _, final, source = self.provider.load(self.capture([]), self.run, self.run)
        self.assertEqual(final, [0.] * 94)
        self.assertTrue(source["rf_available"])
        initial, final, source = self.provider.load({}, self.run, self.run)
        self.assertEqual(initial, self.provider.initial)
        self.assertEqual(final, [None] * 94)
        self.assertIn("No saved", source["rf_unavailable_reason"])

    def test_bad_capture_variants_are_masked_even_if_report_claims_pass(self):
        for variant in ("duplicate", "nan", "incomplete", "token", "count", "context", "overflow", "hash", "missing", "symlink"):
            with self.subTest(variant=variant):
                terminal = self.capture()
                report = self.report(terminal)
                path = Path(report["capture_file"])
                records = [json.loads(line) for line in path.read_text().splitlines()]
                if variant == "duplicate":
                    records[1]["cells"].append(records[1]["cells"][0])
                    records[1]["count"] += 1
                elif variant == "nan":
                    records[1]["cells"][0]["energy"] = float("nan")
                elif variant == "incomplete":
                    records.pop()
                elif variant == "token":
                    records[-1]["token"] = "different"
                elif variant == "count":
                    records[1]["count"] = 0
                elif variant == "context":
                    records[1]["nhits"] = "unknown"
                elif variant == "overflow":
                    records[1]["cells"][0]["energy"] = 1e100
                path.write_text("".join(json.dumps(r) + "\n" for r in records))
                report["capture_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                if variant == "hash":
                    path.write_text(path.read_text() + "\n")
                elif variant == "missing":
                    path.unlink()
                elif variant == "symlink":
                    moved = path.with_suffix(".real")
                    path.rename(moved)
                    path.symlink_to(moved)
                _, final, source = self.provider.load(terminal, self.run, self.run)
                self.assertEqual(final, [None] * 94)
                self.assertFalse(source["rf_available"])
                if path.is_symlink():
                    path.unlink()

    def test_reference_mismatch_rejects_run(self):
        terminal = self.capture()
        self.report(terminal)["reference_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "reference_sha256 mismatch"):
            self.provider.load(terminal, self.run, self.run)

    def test_complete_capture_with_failed_process_is_retained_but_failed_logging_is_masked(self):
        _, final, _ = self.provider.load(self.capture(process_exit=7), self.run, self.run)
        self.assertEqual(final, self.provider.initial)
        _, final, _ = self.provider.load(self.capture(log_exit=1), self.run, self.run)
        self.assertEqual(final, [None] * 94)

    def test_explicit_report_file_and_renamed_root_are_portable(self):
        terminal = self.capture()
        report = self.run / "validation/fastcalo-result.json"
        report.write_text(json.dumps(terminal["validation"].pop("numerical_validation")))
        terminal["validation"]["numerical_validation_file"] = str(report)
        moved = self.root / "renamed-experiment"
        shutil.move(self.run, moved)
        _, final, source = self.provider.load(terminal, moved, moved)
        self.assertEqual(final, self.provider.initial)
        self.assertTrue(source["rf_available"])

    def test_other_attempt_or_parent_symlink_is_never_used(self):
        terminal = self.capture()
        child = self.run / "continue-1"
        child.mkdir()
        _, final, source = self.provider.load(terminal, self.run, child)
        self.assertEqual(final, [None] * 94)
        self.assertIn("different validation attempt", source["rf_unavailable_reason"])
        validation = self.run / "validation"
        saved = self.run / "saved-validation"
        validation.rename(saved)
        validation.symlink_to(saved, target_is_directory=True)
        _, final, _ = self.provider.load(terminal, self.run, self.run)
        self.assertEqual(final, [None] * 94)

    def test_fresh_sessions_use_their_own_endpoints_and_never_fall_back(self):
        first = self.metadata(**self.capture())
        self.messages(session="s1")
        child = self.run / "continue-1"
        self.messages(child, "s2")
        last = self.metadata(child, **self.capture(self.cells[:7], child))
        # Deliberately leave an old aggregate result in the root summary.
        self.save({**first, "attempts": [first, last]})
        rows = read_run(self.run, result_boundary=self.provider)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].boundaries["rf"], self.provider.initial)
        self.assertEqual(rows[1].boundaries["rf"][46:92], [1.] * 7 + [0.] * 39)
        self.assertEqual(rows[1].metadata["result_boundary"]["attempt"], "continue-1")
        last.pop("validation")
        self.save({**first, "attempts": [first, last]})
        rows = read_run(self.run, result_boundary=self.provider)
        self.assertEqual(rows[1].boundaries["rf"], [None] * 94)

    def test_resumed_session_uses_last_attempt_not_prior_success(self):
        first = self.metadata(**self.capture())
        self.messages()
        child = self.run / "continue-1"
        self.messages(child)
        self.save({**first, "attempts": [first, self.metadata(child)]})
        rows = read_run(self.run, result_boundary=self.provider)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].boundaries["rf"], [None] * 94)

    def test_validation_after_provider_retry_belongs_to_last_retry_only(self):
        self.messages(session="s1")
        retry = self.run / "retry-1"
        self.messages(retry, "s2")
        outer = self.metadata(retry, **self.capture(), provider_attempts=[self.metadata(), self.metadata(retry)])
        self.save(self.metadata(attempts=[outer]))
        first, last = read_run(self.run, result_boundary=self.provider)
        self.assertEqual(first.boundaries["rf"], [None] * 94)
        self.assertEqual(last.boundaries["rf"], self.provider.initial)
        self.assertEqual(last.metadata["result_boundary"]["attempt"], ".")

    @unittest.skipIf(torch is None, "optional torch dependency not installed")
    def test_prepare_train_export_and_compatibility_for_gru_and_rnn(self):
        from agent_state_model.cli import parser, prepare
        from agent_state_model.training import export_states, load_dataset, train
        self.messages()
        self.save(self.metadata(**self.capture(self.cells[:7])))
        output = self.root / "dataset.pt"
        args = parser().parse_args(["prepare", "--results-dir", str(self.root), "--output", str(output),
                                    "--code-boundary-source", "changes", "--embedding-dim", "16"])
        with contextlib.redirect_stdout(io.StringIO()):
            summary = prepare(args)
        data = load_dataset(output)
        sample = data["samples"][0]
        self.assertEqual(len(data["result_features"]), 94)
        self.assertEqual(summary["result_boundary_availability"], {"available": 1})
        self.assertTrue(sample["r0_mask"].all() and sample["rf_mask"].all())
        manifest = json.loads(Path(summary["fragment_exports"][0]["manifest_file"]).read_text())
        entry = manifest["trajectories"][0]
        self.assertEqual(entry["boundaries"]["rf"]["dataset_mask"], [True] * 94)
        self.assertEqual(entry["result_boundary"]["capture_sha256"], sample["metadata"]["result_boundary"]["capture_sha256"])
        for cell in ("gru", "rnn"):
            with self.subTest(cell=cell), contextlib.redirect_stdout(io.StringIO()):
                folder = self.root / cell
                metrics = train(data, folder, epochs=1, hidden_dim=8, validation_fraction=0, test_fraction=0, cell_type=cell)
                baseline = metrics["result_prediction"]["train"]["reference_baseline"]
                self.assertEqual(baseline["runs"], 1)
                self.assertGreater(baseline["energy_mae"], 0.)
                export_states(data, folder / "model.pt", folder / "states.pt")
                saved = torch.load(folder / "states.pt", weights_only=True)
                self.assertEqual(saved["result_boundary"], self.provider.config)
                wrong = {**data, "result_boundary": {**data["result_boundary"], "reference_sha256": "0" * 64}}
                with self.assertRaisesRegex(ValueError, "incompatible result_boundary"):
                    export_states(wrong, folder / "model.pt", folder / "wrong.pt")
                self.assertFalse((folder / "wrong.pt").exists())

    @unittest.skipIf(torch is None, "optional torch dependency not installed")
    def test_prefix_masks_terminal_values_in_dataset_and_fragment_manifest(self):
        from agent_state_model.cli import parser, prepare
        self.messages()
        self.save(self.metadata(**self.capture()))
        output = self.root / "dataset.pt"
        args = parser().parse_args(["prepare", "--results-dir", str(self.root), "--output", str(output),
                                    "--code-boundary-source", "changes", "--max-exchanges", "1"])
        with contextlib.redirect_stdout(io.StringIO()):
            summary = prepare(args)
        sample = torch.load(output, weights_only=True)["samples"][0]
        self.assertTrue(sample["r0_mask"].all())
        self.assertFalse(sample["rf_mask"].any())
        self.assertEqual(summary["result_boundary_availability"], {"prefix_truncated": 1})
        manifest = json.loads(Path(summary["fragment_exports"][0]["manifest_file"]).read_text())
        self.assertEqual(manifest["trajectories"][0]["boundaries"]["rf"]["dataset_mask"], [False] * 94)

    def test_prepare_boundary_defaults_and_independent_overrides(self):
        from agent_state_model.cli import parser
        cli = parser()
        for flags, code, result in (
            ([], "source-metrics", "fastcalo-cells"),
            (["--code-boundary-source", "changes"], "changes", "fastcalo-cells"),
            (["--result-boundary-source", "status"], "source-metrics", "status"),
            (["--code-boundary-source", "changes", "--result-boundary-source", "status"], "changes", "status"),
        ):
            with self.subTest(flags=flags):
                args = cli.parse_args(["prepare", *flags])
                self.assertEqual((args.code_boundary_source, args.result_boundary_source), (code, result))

    @unittest.skipIf(torch is None, "optional torch dependency not installed")
    def test_custom_boundary_file_replaces_both_defaults(self):
        from agent_state_model.cli import parser, prepare
        self.messages()
        self.save(self.metadata())
        custom = self.root / "custom.json"
        custom.write_text(json.dumps({"code_features": ["lines"], "result_features": ["error"],
                                      "runs": {self.run.name: {"cf": [10], "rf": [0.5]}}}))
        args = parser().parse_args(["prepare", "--results-dir", str(self.root), "--output", str(self.root / "dataset.pt"),
                                    "--boundaries", str(custom)])
        with contextlib.redirect_stdout(io.StringIO()):
            summary = prepare(args)
        self.assertEqual(summary["code_boundary"]["source"], "custom")
        self.assertEqual(summary["result_boundary"]["source"], "custom")
        self.assertEqual(summary["boundary_observed_components"], {"c0": 0, "r0": 0, "cf": 1, "rf": 1})

    @unittest.skipIf(torch is None, "optional torch dependency not installed")
    def test_cli_rejects_conflicting_boundary_sources(self):
        from agent_state_model.cli import parser, prepare
        for options in (["--result-boundary-source", "status", "--result-reference", str(DEFAULT_REFERENCE)],
                        ["--boundaries", "unused.json", "--code-boundary-source", "source-metrics"],
                        ["--result-boundary-source", "fastcalo-cells", "--boundaries", "unused.json"]):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "requires|cannot be combined"):
                prepare(parser().parse_args(["prepare", *options]))

    @unittest.skipIf(torch is None, "optional torch dependency not installed")
    def test_reference_baseline_uses_raw_energies_and_ignores_unknown_targets(self):
        from agent_state_model.training import fit_scaler, result_prediction_metrics
        class CopyInitial:
            def eval(self):
                pass

            def __call__(self, x, lengths, c0, r0, **kwargs):
                return {"rf": r0}

        sample = {"x": torch.zeros(2, 4)}
        for key in ("c0", "cf", "r0", "rf"):
            sample[key] = torch.tensor(self.provider.initial if key[0] == "r" else [0.])
            sample[key + "_mask"] = torch.ones_like(sample[key], dtype=torch.bool)
        scaler = fit_scaler([sample])
        metrics = result_prediction_metrics(CopyInitial(), [sample], [0], scaler, 1, "cpu", 46)
        self.assertEqual(metrics["reference_baseline"], {"runs": 1, "scaled_mse": 0., "energy_mae": 0., "energy_rmse": 0.})
        # The absolute error of a single reference cell is 46 units, so mean
        # absolute energy error across the 46 axes is exactly one unit.
        sample["rf"] = sample["rf"].clone()
        sample["rf"][0] += 46.
        metrics = result_prediction_metrics(CopyInitial(), [sample], [0], scaler, 1, "cpu", 46)
        self.assertAlmostEqual(metrics["reference_baseline"]["energy_mae"], 1., places=6)
        self.assertAlmostEqual(metrics["reference_baseline"]["energy_rmse"], 46 ** .5, places=6)
        sample["rf_mask"][:] = False
        metrics = result_prediction_metrics(CopyInitial(), [sample], [0], scaler, 1, "cpu", 46)
        self.assertEqual(metrics, {"model": None, "reference_baseline": None})


if __name__ == "__main__":
    unittest.main()
