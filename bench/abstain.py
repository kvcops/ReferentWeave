"""When should the system say "I could not find this"?

Real questions are asked twice: once with the right article in the library
and once with that article removed. The best reranker score of each run shows how
well one threshold separates "answerable" from "not in your documents". The
threshold is chosen on one half of the questions and tested on the other half.

    uv run python bench/abstain.py squad
    uv run python bench/abstain.py nq
"""

from __future__ import annotations

import argparse
import json

import datasets as ds
import numpy as np
from retrieval import OUT, Cached, clusters_for

from referentweave.config import Settings
from referentweave.encoders import Embedder, Reranker
from referentweave.search import chunk_vectors, embed_text
from referentweave.vectors import VectorIndex
from referentweave.weave import notes, weave


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["squad", "nq"])
    ap.add_argument("--queries", type=int, default=120)
    ap.add_argument("--depth", type=int, default=12, help="candidates to rerank per run")
    args = ap.parse_args()
    cfg = Settings()
    data = ds.squad(args.queries, seed=11) if args.dataset == "squad" else ds.nq(300)
    data.queries = data.queries[: args.queries]
    for d, c in zip(data.docs, clusters_for(data, cfg.coref_model)[0], strict=True):
        weave(d.text, d.chunks, c, cfg.min_confidence, cfg.max_links)
    lanes = [(d.text[c.start : c.end], d.title, notes(d.text, c)) for d in data.docs for c in d.chunks]
    texts = [embed_text(*x) for x in lanes]
    owner = np.array([i for i, d in enumerate(data.docs) for _ in d.chunks])
    embedder = Embedder(cfg.embed_model)
    embed = Cached(embedder)
    index = VectorIndex(embedder.dim)
    index.add(range(len(texts)), chunk_vectors(embed, *zip(*lanes, strict=True)))
    judge = Reranker(cfg.rerank_model)
    best: list[tuple[float, float]] = []
    for q, v in zip(data.queries, embed([q.text for q in data.queries]), strict=True):
        article = next(iter(q.gold))[0]
        pair = []
        for allowed in (None, np.flatnonzero(owner != article)):
            ids = [i for i, _ in index.search(v, args.depth, allowed)]
            pair.append(float(judge.score(q.text, [texts[i] for i in ids]).max()))
        best.append((pair[0], pair[1]))
    scores = np.array(best)
    half = len(scores) // 2
    grid = np.arange(-4, 12, 0.25)
    dev = [((scores[:half, 0] >= t).mean() + (scores[:half, 1] < t).mean()) / 2 for t in grid]
    t = float(grid[int(np.argmax(dev))])

    def at(x: float) -> dict[str, float]:
        return {"threshold": x, "answers_kept": round(100 * float((scores[half:, 0] >= x).mean()), 1),
                "missing_detected": round(100 * float((scores[half:, 1] < x).mean()), 1)}  # fmt: skip

    report = {
        "test_questions": len(scores) - half, "chosen": at(t), "other": [at(x) for x in (0.0, 4.0, 5.0, 6.0, 7.0, 8.0)],
        "median_present": round(float(np.median(scores[:, 0])), 2),
        "median_absent": round(float(np.median(scores[:, 1])), 2),
    }  # fmt: skip
    print(json.dumps(report, indent=2))
    (OUT / f"abstain-{args.dataset}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
