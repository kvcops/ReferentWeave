"""Search inside one document, where the title cannot help.

Every passage of a paper or contract shares its title, so this is where context
has to come from somewhere else. Each question searches its own document only.

    uv run python bench/within.py qasper
    uv run python bench/within.py cuad --rerank 120
"""

from __future__ import annotations

import argparse
import json
import sqlite3

import datasets as ds
import numpy as np
from retrieval import OUT, Cached, clusters_for, mean, paired_ci, score

from referentweave.config import Settings
from referentweave.encoders import Embedder, Reranker
from referentweave.search import chunk_vectors, embed_text, rrf
from referentweave.store import BM25_WEIGHTS, fts_query
from referentweave.weave import breadcrumb, notes, terms, weave


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["qasper", "cuad"])
    ap.add_argument("--docs", type=int, default=60)
    ap.add_argument("--rerank", type=int, default=0)
    args = ap.parse_args()
    cfg = Settings()
    data = (ds.qasper if args.dataset == "qasper" else ds.cuad)(args.docs)
    for d, c in zip(data.docs, clusters_for(data, cfg.coref_model)[0], strict=True):
        weave(d.text, d.chunks, c, cfg.min_confidence, cfg.max_links)
    base = np.cumsum([0] + [len(d.chunks) for d in data.docs])
    flat = [(d, c) for d in data.docs for c in d.chunks]
    gold = [{int(base[d]) + i for d, i in q.gold} for q in data.queries]
    home = [next(iter(q.gold))[0] for q in data.queries]
    linked = sum(bool(c.links) for _, c in flat)
    print(f"{data.name}: {len(data.docs)} docs, {len(flat)} chunks ({linked} with notes), {len(gold)} questions")
    # Questions whose answer passage carries a note: the only ones notes can lift directly.
    noted = [any(flat[g][1].links for g in gs) for gs in gold]

    body = [d.text[c.start : c.end] for d, c in flat]
    crumb = [breadcrumb(d.text, c, d.title) for d, c in flat]
    note = [notes(d.text, c) for d, c in flat]
    term = [terms(d.text, c) for d, c in flat]
    none = [""] * len(flat)
    systems = {
        "text": (none, none, none),
        "text + notes": (none, note, term),
        "text + title and headings": (crumb, none, none),
        "text + title, headings, notes (default)": (crumb, note, term),
    }
    embed = Cached(Embedder(cfg.embed_model))
    qv = embed([cfg.embed_query_prefix + q.text for q in data.queries])
    report: dict = {"dataset": data.name, "documents": len(data.docs), "chunks": len(flat), "chunks_with_notes": linked,
                    "questions": len(gold), "questions_with_noted_answer": sum(noted), "systems": {}}  # fmt: skip
    rows, fused = {}, {}
    for name, (cr, no, te) in systems.items():
        vec = chunk_vectors(embed, body, cr, no)
        db = sqlite3.connect(":memory:")
        db.execute(
            "CREATE VIRTUAL TABLE fts USING fts5(body,woven,crumbs,tokenize='porter unicode61 remove_diacritics 2')"
        )
        db.executemany("INSERT INTO fts(rowid,body,woven,crumbs) VALUES(?,?,?,?)",
                       [(i, *x) for i, x in enumerate(zip(body, te, cr, strict=True))])  # fmt: skip
        rows[name], fused[name] = [], []
        for q, v, g, h in zip(data.queries, qv, gold, home, strict=True):
            lo, hi = int(base[h]), int(base[h + 1])
            dense = (lo + np.argsort(-(vec[lo:hi] @ v), kind="stable")[: cfg.candidates]).tolist()
            kw = [r[0] for r in db.execute(
                "SELECT rowid FROM fts WHERE fts MATCH ? AND rowid BETWEEN ? AND ? "
                "ORDER BY bm25(fts,?,?,?), rowid LIMIT ?",
                (fts_query(q.text), lo, hi - 1, *BM25_WEIGHTS, cfg.candidates))]  # fmt: skip
            f = [i for i, _ in rrf([dense, kw], cfg.rrf_k)]
            fused[name].append(f)
            rows[name].append(score(f, g))
        report["systems"][name] = {
            "all": mean(rows[name]),
            "noted": mean([r for r, x in zip(rows[name], noted, strict=True) if x]),
        }
        print(f"{name:42s} {report['systems'][name]}", flush=True)

    def compare(table: dict, a: str, b: str) -> dict:
        return {m: paired_ci(table[a], table[b], m) for m in ("R@1", "R@3", "MRR@10")}

    names = list(systems)
    report["ci95"] = {f"{b} vs {a}": compare(rows, a, b) for a, b in ((names[0], names[1]), (names[2], names[3]))}
    print(json.dumps(report["ci95"]))
    if args.rerank:
        judge = Reranker(cfg.rerank_model)
        pick = np.random.default_rng(1).permutation(len(gold))[: args.rerank].tolist()
        ranked: dict = {}
        for name, (cr, no, _) in systems.items():
            ranked[name] = []
            for i in pick:
                cand = fused[name][i][: cfg.rerank_top]
                s = judge.score(data.queries[i].text, [embed_text(body[j], cr[j], no[j]) for j in cand])
                ranked[name].append(score([cand[j] for j in np.argsort(-s, kind="stable")], gold[i]))
            report.setdefault("reranked", {"questions": len(pick)})[name] = mean(ranked[name])
            print("reranked", name, mean(ranked[name]), flush=True)
        report["reranked_ci95"] = {
            f"{b} vs {a}": compare(ranked, a, b) for a, b in ((names[0], names[1]), (names[2], names[3]))
        }
        print(json.dumps(report["reranked_ci95"]))
    (OUT / f"within-{args.dataset}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
