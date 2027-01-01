"""Exact search against TurboVec candidates with full-precision rescoring.

Vectors are synthetic (clustered), because this measures speed and recall of the
index, not meaning.    uv run python bench/vectors.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from referentweave.vectors import VectorIndex

DIM, K = 384, 50


def main() -> None:
    rng = np.random.default_rng(1)
    centres = rng.normal(size=(2000, DIM)).astype(np.float32)
    rows = []
    for n in (20_000, 100_000, 300_000):
        x = centres[rng.integers(0, len(centres), n)] + 0.7 * rng.normal(size=(n, DIM)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        q = x[rng.integers(0, n, 50)] + 0.03 * rng.normal(size=(50, DIM)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        row: dict[str, float] = {"vectors": n}
        found = {}
        for name, threshold in (("exact", 2**60), ("turbovec", 1)):
            index = VectorIndex(DIM, ann_threshold=threshold)
            index.add(range(1, n + 1), x)
            index.search(q[0], K)
            times, hits = [], []
            for v in q:
                t = time.perf_counter()
                hits.append({i for i, _ in index.search(v, K)})
                times.append(1000 * (time.perf_counter() - t))
            row[f"{name}_ms_p50"], found[name] = round(float(np.median(times)), 2), hits
        row["turbovec_recall"] = round(
            float(np.mean([len(a & b) / K for a, b in zip(found["exact"], found["turbovec"], strict=True)])), 4
        )
        rows.append(row)
        print(row)
    (Path(__file__).parent / "results" / "vectors.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
