import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from agent_harness.fastcalo_validation import check_capture
from agent_harness.source_capture import StateCapture, read_snapshot, write_json
from agent_state_model.data import read_run
from agent_state_model.result_boundaries import DEFAULT_REFERENCE, FastCaloResultBoundary

PARSER = all(importlib.util.find_spec(name) for name in ("tree_sitter", "tree_sitter_cuda"))
TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(PARSER, "optional state-model-code parser dependencies not installed")
class SourceMetricsTests(unittest.TestCase):
    def extract(self, text):
        from agent_state_model.source_metrics import SourceMetrics
        return SourceMetrics().extract({"kernel.cu": text.encode()})[1]

    def test_function_statements_parameters_comments_and_complexity(self):
        report = self.extract('''// banner
int f(int a, int b) { // inline
  const char* s = "// not a comment;";
  for(int i=0;i<a;++i) {
    if(a && b) a--;
  }
  return a;
}
''')
        values = report["features"]
        self.assertEqual(values["lines.total"], 8)
        self.assertEqual(values["lines.code"], 7)
        self.assertEqual(values["comments.lines"], 2)
        self.assertEqual(values["functions.count"], 1)
        self.assertEqual(values["statements.total"], 5)
        self.assertEqual(values["function.parameters.mean"], 2)
        self.assertEqual(values["function.cyclomatic.total"], 4)
        self.assertAlmostEqual(values["comments.code_ratio"], 2/7)

    def test_raw_strings_comments_and_cuda_launches(self):
        report = self.extract('''__global__ void kernel() {}
void launch(void) { auto s=R"tag(/* fake */ // fake)tag"; kernel<<<1,2>>>(); }
''')
        self.assertEqual(report["features"]["comments.lines"], 0)
        self.assertEqual(report["features"]["functions.count"], 2)
        self.assertEqual(report["features"]["function.parameters.max"], 0)
        self.assertEqual(report["features"]["function.cyclomatic.total"], 2)

    def test_annotations_and_definitions_are_handled_without_macro_expansion(self):
        report = self.extract('''#define __DEVICE__ __device__
#define KOKKOS_FUNCTION __device__
__DEVICE__ int f(int x) { return x; }
__HOSTDEV__ void g() {}
''')
        self.assertEqual(report["features"]["functions.count"], 2)
        self.assertTrue(report["files"][0]["structural_available"])

    def test_parse_errors_mask_totals_but_keep_line_measurements(self):
        report = self.extract("int broken( { if (\n// bad\n")
        self.assertEqual(report["features"]["lines.total"], 2)
        self.assertEqual(report["features"]["comments.lines"], 1)
        self.assertIsNone(report["features"]["functions.count"])
        self.assertIsNone(report["features"]["function.cyclomatic.total"])

    def test_no_functions_is_known_zero_with_undefined_means_masked(self):
        report = self.extract("// comment only\n\n")
        self.assertEqual(report["features"]["functions.count"], 0)
        self.assertEqual(report["features"]["statements.total"], 0)
        self.assertIsNone(report["features"]["function.parameters.mean"])
        self.assertIsNone(report["features"]["comments.code_ratio"])

    def test_prototypes_are_excluded_and_lambdas_are_counted_once(self):
        report = self.extract("int prototype(int);\nint f() { auto g=[](int x){ if(x) return x; return 0; }; return g(1); }\n")
        self.assertEqual(report["features"]["functions.count"], 2)
        self.assertEqual(report["features"]["function.cyclomatic.total"], 3)
        self.assertEqual(report["features"]["statements.total"], 5)
        self.assertEqual(report["features"]["function.parameters.max"], 1)

    def test_includes_do_not_double_count_functions_and_non_utf8_is_partial(self):
        from agent_state_model.source_metrics import SourceMetrics
        vector, report = SourceMetrics().extract({"a.cu": b'#include "b.cxx"\n', "b.cxx": b"void f() {}\n"})
        self.assertEqual(report["features"]["functions.count"], 1)
        _, report = SourceMetrics().extract({"bad.cxx": b"\xff\n"})
        self.assertEqual(report["features"]["lines.total"], 1)
        self.assertIsNone(report["features"]["lines.code"])
        self.assertIsNone(report["features"]["functions.count"])


@unittest.skipUnless(PARSER, "optional state-model-code parser dependencies not installed")
class CodeBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "results/experiment"
        self.run.mkdir(parents=True)
        self.source = self.root / "workspace/src"
        self.source.mkdir(parents=True)
        (self.source / "kernel.cxx").write_text("int original() { return 0; }\n")
        original = self.root / "original"
        shutil.copytree(self.source, original)
        self.manager = StateCapture(self.run, {"workspace_source": str(self.source), "source_scope": "src",
            "code_reference_dir": str(original), "result_reference_file": str(DEFAULT_REFERENCE), "capture_prompts": True})

    def invocation(self, directory=None, session="s", source="int port() { if (1) return 1; return 0; }\n"):
        directory = directory or self.run
        directory.mkdir(parents=True, exist_ok=True)
        block = self.manager.begin(directory)
        prompt = self.manager.prompt(block, b"The original prompt")
        from agent_harness.source_capture import sha
        meta = {"adapter_kind": "claude", "status": "completed", "run_dir": str(directory),
                "prompt_file": str(prompt), "prompt_sha256": sha(b"The original prompt"),
                "process_cleanup": {"status": "completed"}, "state_capture": block}
        (self.source / "kernel.cxx").write_text(source)
        records = [{"type": "assistant", "sessionId": session, "message": {"id": f"a{i}",
                    "content": [{"type": "text", "text": f"Step {i}"}]}} for i in range(3)]
        (directory / "stdout.txt").write_text("".join(json.dumps(r) + "\n" for r in records))
        self.manager.end(block, meta)
        return meta

    def validation(self, meta, mutate_source=False):
        directory = Path(meta["run_dir"])
        capture = directory / "validation/fastcalo.test/omp-cells.jsonl"
        capture.parent.mkdir(parents=True, exist_ok=True)
        records = [{"type": "capture_start", "schema_version": 1, "backend": "omp", "token": "a" * 32},
                   {"type": "cells", "call_index": 0, "calo_sample": 1, "pdg_id": 11, "nhits": 1220,
                    "count": 46, "cells": json.loads(DEFAULT_REFERENCE.read_text())["cells"]},
                   {"type": "capture_end", "token": "a" * 32, "calls": 1, "returned_calls": 1}]
        capture.write_text("".join(json.dumps(r) + "\n" for r in records))
        report = {"schema_version": 1, "kind": "fastcalo_cell_energy", "backends": {
            "omp": check_capture(DEFAULT_REFERENCE, capture, "omp", "a" * 32)}}
        path = directory / "validation/fastcalo-result.json"
        write_json(path, report)
        meta["validation"] = {"status": "passed", "exit_code": 0, "numerical_validation": report,
                              "numerical_validation_file": str(path)}
        if mutate_source:
            (self.source / "kernel.cxx").write_text("int changed_by_validator;")
        self.manager.bind_validation(meta["state_capture"], meta["validation"], directory)
        return meta

    def save(self, meta):
        write_json(self.run / "metadata.json", meta)

    def test_snapshots_supply_metrics_after_live_workspace_and_prompt_change(self):
        from agent_state_model.code_boundaries import CodeBoundary
        meta = self.invocation()
        meta["prompt_file"] = str(self.root / "changed-prompt")
        Path(meta["prompt_file"]).write_text("unrelated")
        self.save(meta)
        (self.source / "kernel.cxx").write_text("int unrelated;")
        provider = CodeBoundary()
        row, = read_run(self.run, code_boundary=provider)
        self.assertIn("The original prompt", row.texts[0])
        self.assertEqual(row.metadata["prompt_source"], "verified_captured_prompt")
        self.assertEqual(row.boundaries["c0"][provider.features.index("function.cyclomatic.total")], 1)
        self.assertEqual(row.boundaries["cf"][provider.features.index("function.cyclomatic.total")], 2)
        moved = self.root / "renamed-run"
        shutil.move(self.run, moved)
        relocated, = read_run(moved, code_boundary=CodeBoundary())
        self.assertEqual(row.boundaries, relocated.boundaries)

    def test_fresh_segments_can_use_actual_start_instead_of_fixed_reference(self):
        from agent_state_model.code_boundaries import CodeBoundary
        first = self.invocation(session="first")
        last = self.invocation(self.run / "continue-1", session="last", source="void next() {}\n")
        self.save({**last, "run_dir": str(self.run), "attempts": [first, last]})
        provider = CodeBoundary("segment-start")
        rows = read_run(self.run, code_boundary=provider)
        feature = provider.features.index("function.cyclomatic.total")
        self.assertEqual([r.boundaries["c0"][feature] for r in rows], [1, 2])
        fixed = read_run(self.run, code_boundary=CodeBoundary())
        self.assertEqual([r.boundaries["c0"][feature] for r in fixed], [1, 1])

    def test_changed_code_result_pair_masks_result_but_keeps_known_code(self):
        from agent_state_model.code_boundaries import CodeBoundary
        meta = self.validation(self.invocation(), mutate_source=True)
        self.save(meta)
        row, = read_run(self.run, code_boundary=CodeBoundary(), result_boundary=FastCaloResultBoundary())
        self.assertTrue(any(v is not None for v in row.boundaries["cf"]))
        self.assertEqual(row.boundaries["rf"], [None] * 94)
        self.assertIn("association", row.metadata["result_boundary"]["rf_unavailable_reason"])

    def test_reference_mismatch_rejects_mixed_original_code(self):
        from agent_state_model.code_boundaries import CodeBoundary
        provider = CodeBoundary()
        meta = self.invocation()
        provider.load(self.run, meta, meta)
        meta["state_capture"]["references"]["code"]["tree_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Incompatible original code"):
            provider.load(self.run, meta, meta)

    @unittest.skipUnless(TORCH, "optional torch dependency not installed")
    def test_prepare_failed_run_train_export_and_prefix_masks(self):
        import torch
        from agent_state_model.cli import parser, prepare
        from agent_state_model.training import export_states, load_dataset, train
        meta = self.validation(self.invocation())
        meta["status"] = "validation_failed"
        self.save(meta)
        output = self.root / "dataset.pt"
        options = ["prepare", "--results-dir", str(self.run.parent), "--output", str(output), "--embedding-dim", "16"]
        with contextlib.redirect_stdout(io.StringIO()):
            summary = prepare(parser().parse_args(options))
        data = load_dataset(output)
        self.assertEqual(summary["code_boundary"]["source"], "source-metrics")
        self.assertEqual(summary["result_boundary"]["source"], "fastcalo-cells")
        self.assertEqual(len(data["code_features"]), 16)
        self.assertEqual(len(data["result_features"]), 94)
        sample = data["samples"][0]
        self.assertTrue(sample["c0_mask"].all() and sample["cf_mask"].all() and sample["rf_mask"].all())
        self.assertTrue(sample["metadata"]["result_boundary"]["rf_available"])
        for cell in ("gru", "rnn"):
            with self.subTest(cell=cell), contextlib.redirect_stdout(io.StringIO()):
                folder = self.root / cell
                metrics = train(data, folder, epochs=1, hidden_dim=8, validation_fraction=0, test_fraction=0, cell_type=cell)
                self.assertGreater(metrics["code_baselines"]["train"]["copy_c0"]["scaled_mse"], 0)
                export_states(data, folder / "model.pt", folder / "states.pt")
                states = torch.load(folder / "states.pt", weights_only=True)
                self.assertEqual(states["code_boundary"], data["code_boundary"])
                wrong = {**data, "code_boundary": {**data["code_boundary"], "reference_tree_sha256": "0" * 64}}
                with self.assertRaisesRegex(ValueError, "incompatible code_boundary"):
                    export_states(wrong, folder / "model.pt", folder / "wrong.pt")
        with contextlib.redirect_stdout(io.StringIO()):
            prepare(parser().parse_args(options + ["--max-exchanges", "1"]))
        sample = load_dataset(output)["samples"][0]
        self.assertTrue(sample["c0_mask"].all())
        self.assertFalse(sample["cf_mask"].any() or sample["rf_mask"].any())


if __name__ == "__main__":
    unittest.main()
