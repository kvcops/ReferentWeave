"""Hybrid retrieval: dense + BM25, rank fusion, then a cross-encoder."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .encoders import Embedder, Reranker
from .store import Store
from .vectors import VectorIndex

log = logging.getLogger(__name__)

MAX_QUERY = 2000


def embed_text(body: str, crumbs: str, notes: str) -> str:
    """What the models read. The stored source text stays as it is."""
    out = f"{crumbs}\n{body}" if crumbs else body
    return f"{out}\n\n[Resolved context: {notes}]" if notes else out


def chunk_vectors(
    embed: Callable[[list[str]], np.ndarray], bodies: Sequence[str], crumbs: Sequence[str], notes: Sequence[str]
) -> np.ndarray:
    """One unit vector per chunk: halfway between the chunk read alone and read with notes.

    A wrong note can then move a chunk only half as far, and a right one still
    makes it findable. Measured in bench/retrieval.py.
    """
    out = np.array(embed([embed_text(b, c, "") for b, c in zip(bodies, crumbs, strict=True)]), np.float32)
    noted = [i for i, n in enumerate(notes) if n]
    if noted:
        both = out[noted] + embed([embed_text(bodies[i], crumbs[i], notes[i]) for i in noted])
        out[noted] = both / np.maximum(np.linalg.norm(both, axis=1, keepdims=True), 1e-9)
    return out


def rrf(
    rankings: Sequence[Sequence[int]], k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[int, float]]:
    """Reciprocal rank fusion with stable, deterministic ties."""
    score: dict[int, float] = {}
    for ranking, w in zip(rankings, weights or [1.0] * len(rankings), strict=True):
        for rank, item in enumerate(ranking, 1):
            score[item] = score.get(item, 0.0) + w / (k + rank)
    return sorted(score.items(), key=lambda t: (-t[1], t[0]))


@dataclass(slots=True)
class Hit:
    chunk: dict[str, Any]
    score: float
    dense_rank: int | None
    keyword_rank: int | None
    fused_rank: int


@dataclass(slots=True)
class Result:
    hits: list[Hit]
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


class Searcher:
    def __init__(
        self, store: Store, index: VectorIndex, embedder: Embedder, reranker: Reranker | None,
        candidates: int = 50, rerank_top: int = 24, rrf_k: int = 60,
    ) -> None:  # fmt: skip
        self.store, self.index, self.embedder, self.reranker = store, index, embedder, reranker
        self.candidates, self.rerank_top, self.rrf_k = candidates, rerank_top, rrf_k

    def search(self, query: str, top_k: int = 5, doc_ids: Sequence[str] | None = None, rerank: bool = True) -> Result:
        query = " ".join(query.split())[:MAX_QUERY]
        res = Result([])
        if not query or (doc_ids is not None and not doc_ids):
            return res
        clock = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            res.timings[name] = round((now - clock) * 1000, 2)
            clock = now

        dense: list[int] = []
        try:
            allowed = self.store.chunk_ids(doc_ids) if doc_ids is not None else None
            vector = self.embedder.query(query)
            lap("embed")
            dense = [i for i, _ in self.index.search(vector, self.candidates, allowed)]
        except Exception:
            log.exception("dense search failed")
            res.warnings.append("Meaning search failed; results use keywords only.")
        lap("dense")
        keyword = [i for i, _ in self.store.keyword(query, self.candidates, doc_ids)]
        lap("keyword")

        fused = rrf([dense, keyword], self.rrf_k)
        want = max(top_k, self.rerank_top if rerank and self.reranker else 0)
        rows = self.store.chunks([i for i, _ in fused[: want * 2]])
        d_rank = {i: r for r, i in enumerate(dense, 1)}
        k_rank = {i: r for r, i in enumerate(keyword, 1)}
        pool: list[Hit] = []
        seen: set[str] = set()
        for r, (i, s) in enumerate(fused, 1):
            row = rows.get(i)
            if row is None:
                continue
            key = " ".join(row["text"].split()).lower()
            if key in seen:  # the same paragraph in two documents
                continue
            seen.add(key)
            pool.append(Hit(row, s, d_rank.get(i), k_rank.get(i), r))
            if len(pool) == want:
                break
        res.counts = {"dense": len(dense), "keyword": len(keyword), "fused": len(fused), "reranked": 0}
        lap("fuse")

        if rerank and self.reranker and pool:
            try:
                # The judge sees the notes as well. Without them "It was delayed"
                # would be thrown out right after the index worked to find it.
                texts = [embed_text(h.chunk["text"], h.chunk["crumbs"], h.chunk["notes"]) for h in pool]
                for h, s in zip(pool, self.reranker.score(query, texts), strict=True):
                    h.score = float(s)
                pool.sort(key=lambda h: (-h.score, h.fused_rank))
                res.counts["reranked"] = len(pool)
            except Exception:
                log.exception("rerank failed")
                res.warnings.append("Reranker failed; results use fused order.")
            lap("rerank")
        res.hits = pool[:top_k]
        return res
