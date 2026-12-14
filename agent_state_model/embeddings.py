"""Frozen text representations: a deterministic lexical baseline or a local ST."""
from __future__ import annotations

from collections import Counter
import hashlib
import math
import re

import torch
from torch.nn import functional as F


class HashEncoder:
    """Signed word/unigram-bigram feature hashing; this is not a semantic model."""

    def __init__(self, dimension: int = 128):
        if dimension < 8:
            raise ValueError("Hash embedding dimension must be at least 8")
        self.dimension = dimension
        self.config = {"kind": "hash", "dimension": dimension, "version": 1}

    def encode(self, texts: list[str]) -> torch.Tensor:
        rows = []
        for text in texts:
            row = [0.] * self.dimension
            tokens = re.findall(r"[\w]+|[^\w\s]", text.lower())
            counts = Counter(tokens)
            counts.update(a + "\x00" + b for a, b in zip(tokens, tokens[1:]))
            for token, count in counts.items():
                digest = hashlib.blake2b(token.encode(), digest_size=8, person=b"agent-st").digest()
                bucket = int.from_bytes(digest[:7], "little") % self.dimension
                sign = 1 if digest[7] & 1 else -1
                row[bucket] += sign * (1 + math.log(count))
            rows.append(row)
        return F.normalize(torch.tensor(rows, dtype=torch.float32), dim=-1)


class SentenceEncoder:
    """Token-chunk long observations before length-weighted mean pooling."""

    def __init__(self, model: str, *, revision: str | None = None,
                 local_files_only: bool = True, batch_size: int = 32, device: str = "cpu"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ValueError("Install the state-model-semantic extra for Sentence Transformer embeddings") from exc
        self.model = SentenceTransformer(model, revision=revision, device=device,
                                         local_files_only=local_files_only, trust_remote_code=False)
        self.model.eval()
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.batch_size = batch_size
        self.config = {"kind": "sentence-transformer", "model": model, "revision": revision,
                       "dimension": self.dimension, "pooling": "token-chunk-weighted-mean-v1",
                       "max_seq_length": self.model.max_seq_length}

    @torch.no_grad()
    def encode(self, texts: list[str]) -> torch.Tensor:
        tokenizer = self.model.tokenizer
        size = self.model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
        if size < 1:
            raise ValueError("Encoder has no room for text tokens")
        vectors = []
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
            chunks = [ids[i:i + size] for i in range(0, len(ids), size)] or [[]]
            total, weight = torch.zeros(self.dimension), 0
            for start in range(0, len(chunks), self.batch_size):
                batch = chunks[start:start + self.batch_size]
                strings = [tokenizer.decode(chunk, skip_special_tokens=True) for chunk in batch]
                encoded = self.model.encode(strings, batch_size=self.batch_size, convert_to_tensor=True,
                                            normalize_embeddings=False, show_progress_bar=False).cpu()
                sizes = torch.tensor([max(1, len(chunk)) for chunk in batch], dtype=encoded.dtype)
                total += (encoded * sizes[:, None]).sum(0)
                weight += sizes.sum().item()
            vectors.append(F.normalize(total / weight, dim=0))
        return torch.stack(vectors)
