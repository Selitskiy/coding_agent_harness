import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional torch dependency not installed")
class StateModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def sample(self, name, session=None, group=None, length=4):
        from agent_state_model.embeddings import HashEncoder
        row = {"run_id": name, "group_id": group or name,
               "x": HashEncoder(16).encode([f"message {i} {name}" for i in range(length)]),
               "metadata": {"session_ids": [session or name], "task_key": name},
               "provenance": [{"line": i} for i in range(length)]}
        for key in ("c0", "cf", "r0", "rf"):
            row[key] = torch.tensor([float(length)])
            row[key + "_mask"] = torch.tensor([key != "r0"])
        return row

    def test_padding_nan_causality_and_missing_terminal_gradients(self):
        from agent_state_model.model import AgentStateModel, objective
        torch.manual_seed(7)
        model = AgentStateModel(8, 2, 2, 12, feedback_mode="dual_residual", boundary_masks=True)
        x = torch.randn(2, 5, 8)
        lengths = torch.tensor([5, 2])
        c0, r0 = torch.zeros(2, 2), torch.zeros(2, 2)
        a = model(x, lengths, c0, r0)
        padded = x.clone()
        padded[1, 2:] = float("nan")
        b = model(padded, lengths, c0, r0)
        self.assertTrue(torch.allclose(a["hf"], b["hf"]))
        future = x.clone()
        future[:, 2:] += 50
        c = model(future, lengths, c0, r0)
        self.assertTrue(torch.allclose(a["pred"][:, :2], c["pred"][:, :2]))
        unknown = torch.full((2, 2), float("nan"))
        loss, losses = objective(b, padded, unknown, unknown, w_code=1., w_result=1.)
        loss.backward()
        self.assertEqual(float(losses["code"]), 0.)
        self.assertEqual(float(losses["result"]), 0.)
        self.assertTrue(torch.isfinite(model.cell.weight_hh.grad).all())
        self.assertGreater(float(model.cell.weight_hh.grad.abs().sum()), 0)

    def test_related_sessions_never_cross_splits(self):
        from agent_state_model.training import split_samples
        rows = [self.sample(str(i)) for i in range(8)]
        rows[0]["metadata"]["session_ids"] = ["overlap"]
        rows[1]["metadata"]["session_ids"] = ["overlap"]
        rows[2]["group_id"] = rows[3]["group_id"]
        split = split_samples(rows)
        membership = {i: name for name, indices in split.items() for i in indices}
        self.assertEqual(membership[0], membership[1])
        self.assertEqual(membership[2], membership[3])
        self.assertEqual(split, split_samples(rows))

    def test_scaler_is_fit_on_training_only_and_masks_unseen_features(self):
        from agent_state_model.training import collate, fit_scaler
        train, heldout = self.sample("train"), self.sample("test")
        train["c0_mask"][:] = False
        train["cf_mask"][:] = False
        heldout["cf"][:] = 1e8
        scaler = fit_scaler([train])
        before = scaler["code"]["mean"].clone()
        batch = collate([heldout], scaler)
        self.assertFalse(batch["cf_mask"].any())
        self.assertTrue(torch.equal(before, scaler["code"]["mean"]))

    def test_end_to_end_training_checkpoint_export_and_comparison(self):
        from agent_state_model.training import train, export_states
        from agent_state_model.comparison import compare_states
        data = {"samples": [self.sample(str(i), length=i + 2) for i in range(6)],
                "embedding": {"kind": "hash", "dimension": 16, "version": 1},
                "aggregation": {"version": 1, "mode": "identity"},
                "code_features": ["lines"], "result_features": ["error"]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                metrics = train(data, root, epochs=2, hidden_dim=8, batch_size=2, seed=3)
            saved = torch.load(root / "model.pt", weights_only=True)
            self.assertIsNotNone(metrics["test"])
            self.assertIn("optimizer_state", saved)
            self.assertEqual(saved["aggregation"], data["aggregation"])
            self.assertEqual(saved["split"], {k: v for k, v in json.loads((root / "split.json").read_text()).items() if k in {"train", "validation", "test"}})
            export_states(data, root / "model.pt", root / "states.pt")
            states = torch.load(root / "states.pt", weights_only=True)
            self.assertEqual(len(states["trajectories"]), 6)
            self.assertEqual(states["trajectories"][0]["h"].shape, (2, 8))
            self.assertEqual(states["aggregation"], data["aggregation"])
            with self.assertRaisesRegex(ValueError, "incompatible aggregation"):
                export_states({**data, "aggregation": {"version": 1, "mode": "none"}},
                              root / "model.pt", root / "wrong-mode.pt")
            self.assertFalse((root / "wrong-mode.pt").exists())
            comparison = compare_states(root / "states.pt", "0", "0")
            self.assertEqual(comparison["final_state_euclidean"], 0.)
            self.assertEqual(comparison["dtw_mean_euclidean"], 0.)

    def test_prefix_truncation_disables_terminal_targets(self):
        from agent_state_model.cli import parser, prepare
        from tests.test_agent_state_data import StateDataTests
        fixture = StateDataTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.save(fixture.metadata(validation={"status": "passed", "exit_code": 0}))
        fixture.write(fixture.run / "stdout.txt", [fixture.assistant(str(i), str(i)) for i in range(4)])
        output = fixture.root / "dataset.pt"
        args = parser().parse_args(["prepare", "--results-dir", str(fixture.root), "--output", str(output), "--max-exchanges", "2", "--embedding-dim", "16"])
        with contextlib.redirect_stdout(io.StringIO()):
            summary = prepare(args)
        data = torch.load(output, weights_only=True)
        self.assertEqual(summary["truncated_trajectories"], 1)
        self.assertEqual(len(data["samples"][0]["x"]), 3)
        self.assertFalse(data["samples"][0]["rf_mask"].any())


if __name__ == "__main__":
    unittest.main()
