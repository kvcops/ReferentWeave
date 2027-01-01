"""In-memory vector search derived from the database.

Readers take a snapshot and never block. Small corpora are searched exactly.
Large ones go through TurboVec (4-bit codes, Rust SIMD) for candidates, which
are then rescored with the full vectors.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Snapshot:
    ids: np.ndarray  # int64, ascending
    matrix: np.ndarray  # float32, unit rows
    alive: np.ndarray  # bool


class VectorIndex:
    def __init__(self, dim: int, ann_threshold: int = 150_000, oversample: int = 8) -> None:
        self.dim, self.ann_threshold, self.oversample = dim, ann_threshold, oversample
        self._ids = np.empty(0, np.int64)
        self._buf = np.empty((0, dim), np.float32)
        self._snap = _Snapshot(self._ids, self._buf, np.empty(0, bool))
        self._ann = None
        self._write = threading.Lock()
        self._ann_lock = threading.Lock()

    def __len__(self) -> int:
        return int(self._snap.alive.sum())

    def add(self, ids: Iterable[int], vectors: np.ndarray) -> None:
        new_ids = np.fromiter(ids, np.int64)
        vectors = np.asarray(vectors, np.float32)
        if vectors.shape != (len(new_ids), self.dim):
            raise ValueError(f"expected ({len(new_ids)}, {self.dim}) vectors, got {vectors.shape}")
        if not len(new_ids):
            return
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contain NaN or infinity")
        with self._write:
            snap = self._snap
            n, m = len(snap.ids), len(new_ids)
            if np.any(np.diff(new_ids) <= 0) or (n and new_ids[0] <= snap.ids[-1]):
                raise ValueError("ids must be unique and increasing")
            if n + m > len(self._buf):
                cap = max(1024, n + m, 2 * len(self._buf))
                buf, all_ids = np.empty((cap, self.dim), np.float32), np.empty(cap, np.int64)
                buf[:n], all_ids[:n] = snap.matrix, snap.ids
                self._buf, self._ids = buf, all_ids
            # Rows past n are invisible to current readers, so writing is safe.
            self._buf[n : n + m], self._ids[n : n + m] = vectors, new_ids
            alive = np.concatenate([snap.alive, np.ones(m, bool)])
            self._snap = _Snapshot(self._ids[: n + m], self._buf[: n + m], alive)
            self._sync_ann(new_ids, vectors)

    def remove(self, ids: Iterable[int]) -> None:
        gone = np.fromiter(ids, np.int64)
        if not len(gone):
            return
        with self._write:
            snap = self._snap
            alive = snap.alive & ~np.isin(snap.ids, gone)
            dropped = snap.ids[snap.alive & ~alive]
            if len(alive) > 1024 and alive.sum() < 0.75 * len(alive):
                self._buf, self._ids = snap.matrix[alive].copy(), snap.ids[alive].copy()
                alive = np.ones(len(self._ids), bool)
                self._snap = _Snapshot(self._ids, self._buf, alive)
            else:
                self._snap = _Snapshot(snap.ids, snap.matrix, alive)
            if self._ann is not None:
                with self._ann_lock:
                    for i in dropped.tolist():
                        self._ann.remove(i)

    def _sync_ann(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        snap = self._snap
        if snap.alive.sum() < self.ann_threshold:
            return
        try:
            with self._ann_lock:
                if self._ann is None:
                    from turbovec import IdMapIndex

                    ann = IdMapIndex(dim=self.dim, bit_width=4)
                    rows = np.flatnonzero(snap.alive)
                    sample = np.random.default_rng(0).choice(rows, min(2048, len(rows)), replace=False)
                    ann.calibrate(snap.matrix[np.sort(sample)])
                    ann.add_with_ids(snap.matrix[rows], snap.ids[rows].astype(np.uint64))
                    self._ann = ann
                else:
                    self._ann.add_with_ids(vectors, ids.astype(np.uint64))
        except Exception:
            log.exception("TurboVec unavailable; staying with exact search")
            self._ann, self.ann_threshold = None, 2**62

    def search(self, query: np.ndarray, k: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        """Top ``k`` as ``(id, cosine)``. ``allowed`` restricts the result to those ids."""
        snap, ann = self._snap, self._ann
        if k <= 0 or not len(snap.ids):
            return []
        q = np.asarray(query, np.float32).reshape(-1)
        if allowed is not None:
            rows = np.flatnonzero(snap.alive & np.isin(snap.ids, allowed))
        elif ann is not None:
            with self._ann_lock:
                _, cand = ann.search(q[None, :], min(k * self.oversample, len(ann)))
            rows = np.searchsorted(snap.ids, cand[0].astype(np.int64))
            rows = rows[rows < len(snap.ids)]
            # A concurrent write may know ids this snapshot does not.
            rows = rows[snap.alive[rows] & np.isin(snap.ids[rows], cand[0].astype(np.int64))]
        else:
            rows = None if snap.alive.all() else np.flatnonzero(snap.alive)
        if rows is not None and not len(rows):
            return []
        scores = (snap.matrix if rows is None else snap.matrix[rows]) @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        ids = snap.ids if rows is None else snap.ids[rows]
        top = top[np.lexsort((ids[top], -scores[top]))]
        return [(int(ids[i]), float(scores[i])) for i in top]
