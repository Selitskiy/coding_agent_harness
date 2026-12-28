import contextlib
from copy import deepcopy
from importlib import metadata
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional torch dependency not installed")
class SourceEmbeddingTests(unittest.TestCase):
    def test_incompatible_semantic_stack_fails_before_model_import(self):
        from agent_state_model.cli import main
        for options in (["--code-boundary-source", "changes", "--embedding-model", "unused"],
                        ["--code-boundary-source", "source-embedding", "--code-embedding-model", "unused"]):
            for sentence, transformers in (("6.3.0", "5.20.2"), ("5.1.2", "5.20.2"), ("6.3.0", "4.57.6")):
                packages = {"sentence-transformers": sentence, "transformers": transformers}
                error = io.StringIO()
                with (
                    self.subTest(options=options, packages=packages),
                    patch.object(torch, "__version__", "2.4.1+cu121"),
                    patch("agent_state_model.embeddings.metadata.version", side_effect=packages.__getitem__),
                    patch.dict("sys.modules", {"sentence_transformers": None}),
                    contextlib.redirect_stderr(error),
                    self.assertRaises(SystemExit) as exit_code,
                ):
                    main(["prepare", *options])
                self.assertEqual(exit_code.exception.code, 2)
                for expected in ("torch 2.4.1+cu121", f"sentence-transformers {sentence}",
                                 f"transformers {transformers}", "state-model-semantic", "constraints-cu121.txt"):
                    self.assertIn(expected, error.getvalue())
                self.assertNotIn("Traceback", error.getvalue())

    def test_hash_encoders_stay_available_without_semantic_packages(self):
        from agent_state_model.embeddings import HashEncoder, SentenceEncoder
        from agent_state_model.source_embeddings import SourceEmbedding
        with patch("agent_state_model.embeddings.metadata.version",
                   side_effect=metadata.PackageNotFoundError("sentence-transformers")) as lookup:
            HashEncoder().encode(["message"])
            SourceEmbedding().extract({"a.cu": b"int x;"})
            lookup.assert_not_called()
            for create in (lambda: SentenceEncoder("unused"), lambda: SourceEmbedding(model="unused")):
                with self.assertRaisesRegex(RuntimeError, "state-model-semantic"):
                    create()

    def test_case_sensitive_hash_and_punctuation_are_preserved(self):
        from agent_state_model.source_embeddings import CodeHashEncoder
        encoder = CodeHashEncoder(128)
        sequences = [encoder.tokenize(text) for text in ("return Foo;", "return foo;", "return Foo++;")]
        self.assertIn("++", sequences[2])
        vectors = encoder.encode_sequences(sequences)
        self.assertFalse(torch.equal(vectors[0], vectors[1]))
        self.assertFalse(torch.equal(vectors[0], vectors[2]))
        self.assertTrue(torch.allclose(vectors.norm(dim=1), torch.ones(3)))

    def test_all_source_tokens_are_chunked_without_overlap_or_truncation(self):
        from agent_state_model.source_embeddings import SourceEmbedding
        encoder = SourceEmbedding(dimension=32, chunk_tokens=20)
        source = b"int function() { return 1; }\n" * 50
        vector, report = encoder.extract({"kernel.cu": source})
        chunks = report["files"][0]["chunks"]
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0]["token_start"], 0)
        self.assertEqual(chunks[-1]["token_end"], report["source_tokens"])
        self.assertTrue(all(a["token_end"] == b["token_start"] for a, b in zip(chunks, chunks[1:])))
        self.assertTrue(all(c["input_tokens"] <= 20 for c in chunks))
        self.assertEqual(sum(c["weight"] for c in chunks), report["source_tokens"])
        self.assertAlmostEqual(torch.tensor(vector).norm().item(), 1., places=6)

    def test_weighted_pooling_is_analytic_and_file_order_is_deterministic(self):
        from agent_state_model.source_embeddings import SourceEmbedding
        class Backend:
            dimension, max_tokens, special_tokens = 2, 5, 0
            config = {"kind": "analytic-test", "dimension": 2}
            def tokenize(self, text):
                return [] if text.startswith("// file:") else text.split()
            def encode_sequences(self, sequences):
                return torch.tensor([[1., 0.] if row[0] == "a" else [0., 1.] for row in sequences])
        encoder = SourceEmbedding(backend=Backend())
        a, report = encoder.extract({"a.cu": b"a a a", "b.cu": b"b"})
        self.assertTrue(torch.allclose(torch.tensor(a), torch.tensor([3., 1.]) / 10 ** .5))
        b, _ = encoder.extract({"b.cu": b"b", "a.cu": b"a a a"})
        self.assertEqual(a, b)
        self.assertEqual(encoder.cache_hits, 1)
        self.assertEqual([r["pool_weight"] for r in report["files"]], [3, 1])

    def test_empty_scope_and_empty_file_are_known_and_invalid_utf8_is_rejected(self):
        from agent_state_model.source_embeddings import SourceEmbedding
        encoder = SourceEmbedding(dimension=16)
        vector, report = encoder.extract({})
        self.assertEqual(vector, [0.] * 16)
        self.assertTrue(report["empty_scope"])
        vector, report = encoder.extract({"empty.cu": b""})
        self.assertFalse(report["empty_scope"])
        self.assertEqual(report["source_tokens"], 0)
        self.assertEqual(report["files"][0]["pool_weight"], 1)
        self.assertGreater(torch.tensor(vector).norm().item(), .99)
        with self.assertRaises(UnicodeError):
            encoder.extract({"bad.cu": b"\xff"})

    def test_cache_accounts_for_contents_paths_and_encoder_configuration(self):
        from agent_state_model.source_embeddings import SourceEmbedding
        encoder = SourceEmbedding(dimension=32, chunk_tokens=20)
        first, a = encoder.extract({"a.cu": b"int x;"})
        _, b = encoder.extract({"a.cu": b"int y;"})
        _, c = encoder.extract({"b.cu": b"int x;"})
        _, d = SourceEmbedding(dimension=32, chunk_tokens=21).extract({"a.cu": b"int x;"})
        self.assertEqual(len({r["cache_key"] for r in (a,b,c,d)}), 4)
        a["files"][0]["embedding"][0] = 999.
        self.assertEqual(first, encoder.extract({"a.cu": b"int x;"})[0])
        self.assertNotEqual(encoder.extract({"a.cu": b"int x;"})[1]["files"][0]["embedding"][0], 999.)
        _, added = encoder.extract({"a.cu": b"int x;", "b.cu": b"void extra(){}"})
        self.assertNotEqual(added["embedding"], first)

    def test_identity_scaling_squared_l2_and_empty_cosine_metrics(self):
        from agent_state_model.training import collate, code_embedding_metrics, fit_scaler, loss_for
        from agent_state_model.model import AgentStateModel
        sample = {"x": torch.zeros(2, 4)}
        for key in ("c0", "cf", "r0", "rf"):
            sample[key] = torch.tensor([1., 0.] if key == "c0" else [0., 1.] if key == "cf" else [0.])
            sample[key + "_mask"] = torch.ones_like(sample[key], dtype=torch.bool)
        scaler = fit_scaler([sample], code_transform="identity")
        batch = collate([sample], scaler)
        self.assertTrue(torch.equal(batch["c0"][0], sample["c0"]))
        self.assertTrue(torch.equal(batch["cf"][0], sample["cf"]))
        model = AgentStateModel(4, 2, 1, hidden_dim=8, boundary_masks=True)
        from agent_state_model.training import forward
        out = forward(model, batch)
        out["cf"] = batch["c0"].clone().requires_grad_()
        total, losses = loss_for(out, batch, dict(w_pred=0.,w_rec=0.,w_code=1.,w_result=0.,w_consistency=0.), "mse")
        self.assertEqual(float(losses["code"]), 2.)
        total.backward()
        self.assertIsNotNone(out["cf"].grad)
        metrics = code_embedding_metrics(model, [sample], [0], scaler, 1, "cpu")
        self.assertEqual(metrics["copy_c0"]["squared_l2"], 2.)
        self.assertEqual(metrics["copy_c0"]["cosine_similarity"], 0.)
        sample["cf"][:] = 0
        metrics = code_embedding_metrics(model, [sample], [0], scaler, 1, "cpu")
        self.assertIsNone(metrics["copy_c0"]["cosine_similarity"])
        self.assertEqual(metrics["copy_c0"]["cosine_runs"], 0)
        sample["cf_mask"][:] = False
        self.assertEqual(code_embedding_metrics(model, [sample], [0], scaler, 1, "cpu"), {"model": None, "copy_c0": None})

    def test_saved_sources_prepare_export_vectors_and_gru_rnn_roundtrip(self):
        from tests.test_agent_state_code_boundaries import CodeBoundaryTests
        from agent_state_model.cli import parser, prepare
        from agent_state_model.training import export_states, load_dataset, train
        fixture = CodeBoundaryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.save(fixture.validation(fixture.invocation()))
        output = fixture.root / "dataset.pt"
        options = ["prepare", "--results-dir", str(fixture.run.parent), "--output", str(output),
                   "--code-boundary-source", "source-embedding", "--code-embedding-dim", "32",
                   "--code-chunk-tokens", "20", "--result-boundary-source", "fastcalo-cells", "--embedding-dim", "16"]
        with contextlib.redirect_stdout(io.StringIO()):
            summary = prepare(parser().parse_args(options))
        data = load_dataset(output)
        self.assertEqual(data["code_boundary"]["source"], "source-embedding")
        self.assertEqual(data["samples"][0]["c0"].shape, (32,))
        self.assertTrue(data["samples"][0]["cf_mask"].all())
        self.assertEqual(len(data["result_features"]), 94)
        exported = summary["fragment_exports"][0]
        vectors = torch.load(exported["code_embeddings_file"], weights_only=True)
        self.assertEqual(vectors["trajectories"][0]["boundaries"]["cf"]["embedding"], data["samples"][0]["cf"].tolist())
        self.assertEqual(len(vectors["trajectories"][0]["code_boundary"]["measurements"]["cf"]["files"]), 1)
        self.assertEqual(Path(exported["code_embeddings_file"]).stat().st_mode & 0o777, 0o600)
        for cell in ("gru", "rnn"):
            with contextlib.redirect_stdout(io.StringIO()):
                folder = fixture.root / cell
                metrics = train(data, folder, epochs=1, hidden_dim=8, validation_fraction=0, test_fraction=0, cell_type=cell)
                export_states(data, folder / "model.pt", folder / "states.pt")
            self.assertIn("cosine_similarity", metrics["code_prediction"]["train"]["model"])
            saved = torch.load(folder / "model.pt", weights_only=True)
            self.assertEqual(saved["scaler"]["code"]["transform"], "identity")
            wrong = deepcopy(data)
            wrong["code_boundary"]["extractor"]["fingerprint"] = "wrong-encoder"
            with self.assertRaisesRegex(ValueError, "incompatible code_boundary"):
                export_states(wrong, folder / "model.pt", folder / "wrong.pt")
        with contextlib.redirect_stdout(io.StringIO()):
            truncated = prepare(parser().parse_args(options + ["--max-exchanges", "1"]))
        sample = load_dataset(output)["samples"][0]
        self.assertTrue(sample["c0_mask"].all())
        self.assertFalse(sample["cf_mask"].any() or sample["rf_mask"].any())
        self.assertFalse(Path(exported["code_embeddings_file"]).exists())
        record = torch.load(truncated["fragment_exports"][0]["code_embeddings_file"], weights_only=True)
        self.assertEqual(record["trajectories"][0]["boundaries"]["cf"]["dataset_mask"], [False] * 32)

    def test_missing_or_invalid_captures_mask_the_entire_embedding(self):
        from tests.test_agent_state_code_boundaries import CodeBoundaryTests
        from agent_state_model.code_boundaries import CodeBoundary
        from agent_state_model.source_embeddings import SourceEmbedding
        from agent_state_model.data import read_run
        fixture = CodeBoundaryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        meta = fixture.invocation()
        meta["state_capture"].pop("end")
        fixture.save(meta)
        provider = CodeBoundary(extractor=SourceEmbedding(dimension=16), source="source-embedding")
        row, = read_run(fixture.run, code_boundary=provider)
        self.assertEqual(row.boundaries["cf"], [None] * 16)
        self.assertTrue(all(v is not None for v in row.boundaries["c0"]))
        # Use a fresh encoder so a previously cached C0 cannot hide the failure.
        provider = CodeBoundary(extractor=SourceEmbedding(dimension=16), source="source-embedding")
        with patch.object(provider.extractor.backend, "encode_sequences", side_effect=RuntimeError("encoder failed")):
            row, = read_run(fixture.run, code_boundary=provider)
        self.assertEqual(row.boundaries["c0"], [None] * 16)
        self.assertIn("encoder failed", row.metadata["code_boundary"]["c0_unavailable_reason"])


@unittest.skipIf(torch is None or importlib.util.find_spec("sentence_transformers") is None,
                 "optional semantic embedding dependency not installed")
class SemanticSourceEmbeddingTests(unittest.TestCase):
    def test_real_local_transformer_chunks_without_truncation_and_is_frozen(self):
        from agent_state_model.embeddings import SentenceEncoder
        from sentence_transformers import SentenceTransformer, models
        from transformers import BertConfig, BertModel, BertTokenizerFast
        from agent_state_model.source_embeddings import SemanticCodeEncoder, SourceEmbedding
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            backbone = root / "bert"
            backbone.mkdir()
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "int", "Foo", "foo", "return", ";", "file", "/", ":", ".", "cu"]
            (backbone / "vocab.txt").write_text("\n".join(vocab) + "\n")
            tokenizer = BertTokenizerFast(vocab_file=str(backbone / "vocab.txt"), do_lower_case=False, model_max_length=32)
            tokenizer.save_pretrained(backbone)
            torch.manual_seed(3)
            BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                                num_attention_heads=2, intermediate_size=24, max_position_embeddings=32)).save_pretrained(backbone)
            transformer = models.Transformer(str(backbone), max_seq_length=32)
            model = SentenceTransformer(modules=[transformer, models.Pooling(16), models.Normalize()])
            local = root / "encoder"
            model.save(str(local))
            messages = SentenceEncoder(str(local)).encode(["int Foo;", "return foo;"])
            self.assertEqual(messages.shape, (2, 16))
            self.assertTrue(torch.isfinite(messages).all())
            backend = SemanticCodeEncoder(str(local), max_tokens=20)
            self.assertFalse(any(p.requires_grad for p in backend.model.parameters()))
            self.assertFalse(backend.model.training)
            encoder = SourceEmbedding(backend=backend, batch_size=3)
            vector, report = encoder.extract({"kernel.cu": (b"int Foo; return Foo;\n" * 20)})
            self.assertGreater(report["chunks"], 1)
            self.assertTrue(all(c["input_tokens"] <= 20 for c in report["files"][0]["chunks"]))
            self.assertEqual(report["files"][0]["chunks"][-1]["token_end"], report["source_tokens"])
            self.assertAlmostEqual(torch.tensor(vector).norm().item(), 1., places=6)
            repeated = SemanticCodeEncoder(str(local), max_tokens=20)
            self.assertEqual(backend.config, repeated.config)
            with torch.no_grad():
                backend.model[0].auto_model.embeddings.word_embeddings.weight[6] += 1
            backend.model.save(str(local))
            changed = SemanticCodeEncoder(str(local), max_tokens=20)
            self.assertNotEqual(changed.config["weights_sha256"], repeated.config["weights_sha256"])


if __name__ == "__main__":
    unittest.main()
