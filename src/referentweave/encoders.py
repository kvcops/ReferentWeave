"""Embedding and reranking models. Loaded once, shared, thread-safe."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .gate import COMPUTE


def _dtype(device: str) -> str:
    # Some checkpoints ship as bfloat16, which is several times slower on most CPUs.
    return "float32" if device == "cpu" else "auto"


class Embedder:
    def __init__(self, name: str, device: str = "cpu", max_tokens: int = 512, query_prefix: str = "") -> None:
        from sentence_transformers import SentenceTransformer

        self.name, self.query_prefix = name, query_prefix
        self.model = SentenceTransformer(name, device=device, model_kwargs={"dtype": _dtype(device)})
        self.model.max_seq_length = min(max_tokens, self.model.max_seq_length or max_tokens)
        self.dim = int(self.model.get_embedding_dimension() or 0)

    def documents(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        # Similar lengths together: less padding, less wasted work.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for i in range(0, len(order), batch_size):
            part = order[i : i + batch_size]
            with COMPUTE.background():
                out[part] = self._encode([texts[j] for j in part])
        return out

    def query(self, text: str) -> np.ndarray:
        with COMPUTE.urgent():
            return self._encode([self.query_prefix + text])[0]

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        out = self.model.encode(list(texts), batch_size=len(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(out, dtype=np.float32)


class Reranker:
    def __init__(self, name: str, device: str = "cpu", max_tokens: int = 512) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self.name = name
        self.model = CrossEncoder(
            name,
            device=device,
            max_length=max_tokens,
            activation_fn=torch.nn.Identity(),
            model_kwargs={"dtype": _dtype(device)},
        )

    def score(self, query: str, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Raw logits; higher is better. Order matches ``texts``."""
        if not texts:
            return np.empty(0, dtype=np.float32)
        with COMPUTE.urgent():
            out = self.model.predict([(query, t) for t in texts], batch_size=batch_size, show_progress_bar=False)
        return np.asarray(out, dtype=np.float32).reshape(-1)
