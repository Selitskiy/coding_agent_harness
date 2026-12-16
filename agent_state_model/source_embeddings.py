"""Frozen, complete source-file chunking and codebase embedding aggregation."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re

import torch
from torch.nn import functional as F


_TOKEN_PATTERN = r'\w+|<=>|>>=|<<=|->\*|\.\.\.|::|->|\.\*|==|!=|<=|>=|&&|\|\||\+\+|--|<<|>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|[^\w\s]'


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class CodeHashEncoder:
    """Case-sensitive C++ token hashing, as an explicitly lexical baseline."""
    special_tokens = 0

    def __init__(self, dimension=256, max_tokens=512):
        if dimension < 8 or max_tokens < 1:
            raise ValueError("Code embedding dimension must be >=8 and chunk tokens positive")
        self.dimension, self.max_tokens = dimension, max_tokens
        self.config = {"kind": "code-hash", "version": 1, "dimension": dimension,
                       "max_input_tokens": max_tokens, "tokenizer": _TOKEN_PATTERN,
                       "case_sensitive": True, "torch": str(torch.__version__)}

    def tokenize(self, text):
        return re.findall(_TOKEN_PATTERN, text)

    def encode_sequences(self, sequences):
        rows = torch.zeros(len(sequences), self.dimension)
        for i, tokens in enumerate(sequences):
            counts = Counter("u:" + token for token in tokens)
            counts.update("b:" + a + "\x00" + b for a, b in zip(tokens, tokens[1:]))
            for token, count in counts.items():
                digest = hashlib.blake2b(token.encode(), digest_size=8, person=b"code-st").digest()
                bucket = int.from_bytes(digest[:7], "little") % self.dimension
                sign = 1 if digest[7] & 1 else -1
                rows[i, bucket] += sign * (1 + math.log(count))
        return F.normalize(rows, dim=-1)


class SemanticCodeEncoder:
    """Feed token-ID chunks directly to a frozen Sentence Transformer.

    Avoid decode/re-tokenize cycles and implicit model context truncation.
    Actual weights, tokenizer and pooling configurations identify the encoder.
    """
    def __init__(self, model, *, revision=None, max_tokens=512, device="cpu", local_files_only=True):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Semantic code embeddings require the state-model-semantic extra") from exc
        if max_tokens < 1:
            raise ValueError("Code chunk tokens must be positive")
        self.model = SentenceTransformer(model, revision=revision, device=device,
                                         local_files_only=local_files_only, trust_remote_code=False)
        self.model.eval().requires_grad_(False)
        self.tokenizer = self.model.tokenizer
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.max_tokens = min(max_tokens, int(self.model.max_seq_length), int(self.tokenizer.model_max_length))
        self.special_tokens = self.tokenizer.num_special_tokens_to_add(pair=False)
        if not self.dimension or self.max_tokens <= self.special_tokens:
            raise ValueError("Code encoder has no embedding dimension or usable token context")
        self.device = device
        weights = hashlib.sha256()
        for name, value in sorted(self.model.state_dict().items()):
            weights.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
            raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            weights.update(memoryview(raw))
        tokenizer_config = {"vocab": self.tokenizer.get_vocab(), "special_tokens": self.tokenizer.special_tokens_map,
                            "padding_side": self.tokenizer.padding_side, "model_input_names": self.tokenizer.model_input_names}
        if hasattr(self.tokenizer, "backend_tokenizer"):
            tokenizer_config["backend"] = self.tokenizer.backend_tokenizer.to_str()
        modules = {name: module.get_config_dict() for name, module in self.model.named_children()
                   if hasattr(module, "get_config_dict")}
        backbones = {name: {key: value for key, value in module.auto_model.config.to_dict().items() if key != "_name_or_path"}
                     for name, module in self.model.named_children() if hasattr(module, "auto_model")}
        self.config = {"kind": "sentence-transformer", "model": str(model), "revision": revision,
                       "weights_sha256": weights.hexdigest(), "tokenizer_sha256": _fingerprint(tokenizer_config),
                       "modules": modules, "backbones": backbones, "dimension": self.dimension, "max_input_tokens": self.max_tokens,
                       "requested_chunk_tokens": max_tokens, "special_tokens": self.special_tokens,
                       "versions": {name: version(name) for name in ("sentence-transformers", "transformers", "tokenizers")},
                       "torch": str(torch.__version__)}

    def tokenize(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)

    @torch.no_grad()
    def encode_sequences(self, sequences):
        prepared = [self.tokenizer.prepare_for_model(ids, add_special_tokens=True, truncation=False,
                    return_attention_mask=True) for ids in sequences]
        if any(len(row["input_ids"]) > self.max_tokens for row in prepared):
            raise ValueError("Code chunk exceeds the encoder context; refusing truncation")
        padded = self.tokenizer.pad(prepared, padding=True, return_tensors="pt", verbose=False)
        features = {key: value.to(self.device) for key, value in padded.items()}
        encoded = self.model(features)["sentence_embedding"].detach().float().cpu()
        if encoded.shape != (len(sequences), self.dimension) or not torch.isfinite(encoded).all():
            raise ValueError("Code encoder returned invalid embedding values or dimensions")
        return F.normalize(encoded, dim=-1)


class SourceEmbedding:
    def __init__(self, *, model=None, revision=None, dimension=256, chunk_tokens=512,
                 batch_size=32, device="cpu", allow_download=False, backend=None):
        if batch_size < 1:
            raise ValueError("Code embedding batch size must be positive")
        self.backend = backend or (SemanticCodeEncoder(model, revision=revision, max_tokens=chunk_tokens,
                                  device=device, local_files_only=not allow_download) if model else
                                  CodeHashEncoder(dimension, chunk_tokens))
        self.features = [f"code.embedding.{i}" for i in range(self.backend.dimension)]
        self.batch_size = batch_size
        self.cache, self.cache_hits = {}, 0
        self.config = {"version": 1, "encoder": self.backend.config, "dimension": self.backend.dimension,
                       "pooling": "source-token-weighted-files-and-chunks-final-l2-v1",
                       "preprocessing": "utf8-crlf-to-lf-preserve-case-comments-punctuation",
                       "path_prefix": "// file: {relative_path}\n", "chunk_overlap": 0,
                       "empty_file_weight": 1, "empty_scope": "known_zero_vector",
                       "extractor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        self.config["fingerprint"] = _fingerprint(self.config)

    @torch.no_grad()
    def extract(self, files):
        digest = _fingerprint({"encoder": self.config["fingerprint"], "files": [
            [path, hashlib.sha256(raw).hexdigest()] for path, raw in sorted(files.items())]})
        if digest in self.cache:
            self.cache_hits += 1
            return deepcopy(self.cache[digest])
        total, total_weight, source_tokens, details = torch.zeros(self.backend.dimension), 0, 0, []
        for path, raw in sorted(files.items()):
            text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
            tokens = self.backend.tokenize(text)
            prefix = self.backend.tokenize(self.config["path_prefix"].format(relative_path=path))
            budget = self.backend.max_tokens - self.backend.special_tokens - len(prefix)
            if budget < 1:
                raise ValueError(f"Code chunk context cannot fit filename prefix and source: {path}")
            spans = [(start, min(start + budget, len(tokens))) for start in range(0, len(tokens), budget)] or [(0, 0)]
            file_total, file_weight, chunks = torch.zeros(self.backend.dimension), 0, []
            for start in range(0, len(spans), self.batch_size):
                batch = spans[start:start + self.batch_size]
                vectors = self.backend.encode_sequences([prefix + tokens[a:b] for a, b in batch])
                if vectors.shape != (len(batch), self.backend.dimension) or not torch.isfinite(vectors).all():
                    raise ValueError("Code encoder returned invalid vectors")
                for (a, b), vector in zip(batch, vectors):
                    weight = max(1, b - a)
                    file_total += vector * weight
                    file_weight += weight
                    chunks.append({"token_start": a, "token_end": b, "weight": weight,
                                   "input_tokens": len(prefix) + b - a + self.backend.special_tokens})
            file_vector = file_total / file_weight
            total += file_vector * file_weight
            total_weight += file_weight
            source_tokens += len(tokens)
            details.append({"path": path, "sha256": hashlib.sha256(raw).hexdigest(), "source_tokens": len(tokens),
                            "pool_weight": file_weight, "chunks": chunks, "embedding": file_vector.tolist(),
                            "norm": float(file_vector.norm())})
        vector = F.normalize(total / max(1, total_weight), dim=0)
        report = {"configuration": self.config, "cache_key": digest, "files": details,
                  "source_tokens": source_tokens, "chunks": sum(len(r["chunks"]) for r in details),
                  "empty_scope": not files, "embedding": vector.tolist(), "norm": float(vector.norm())}
        result = vector.tolist(), report
        self.cache[digest] = deepcopy(result)
        return result
