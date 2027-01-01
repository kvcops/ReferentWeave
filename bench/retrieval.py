"""Does resolving references help retrieval on real questions?

Every system sees the same documents, chunks, models and fusion. Only the text
given to the indexes changes.

    uv run python bench/retrieval.py squad --queries 1500
    uv run python bench/retrieval.py nq --articles 300 --rerank 200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path

import datasets as ds
import numpy as np

from referentweave.config import Settings
from referentweave.coref import CorefModel
from referentweave.encoders import Embedder, Reranker
from referentweave.search import chunk_vectors, embed_text, rrf
from referentweave.store import BM25_WEIGHTS, fts_query
from referentweave.types import Chunk, Mention
from referentweave.vectors import VectorIndex
from referentweave.weave import notes, terms, weave

OUT = Path(__file__).parent / "results"
K = (1, 3, 5, 10)
SINGLE = ", one vector"  # ablation: notes always in the vector, not averaged


def clusters_for(data: ds.Dataset, model: str) -> tuple[list[list[list[Mention]]], float]:
    key = hashlib.sha256(("v3" + model + "".join(d.text for d in data.docs)).encode()).hexdigest()[:16]
    path = ds.CACHE / f"coref-{key}.json"
    if not path.exists():
        m, out, took = CorefModel(model), [], 0.0
        for i in range(0, len(data.docs), 8):
            t = time.perf_counter()
            out += m.resolve_many([(d.text, [(c.start, c.end) for c in d.chunks]) for d in data.docs[i : i + 8]])
            took += time.perf_counter() - t
            print(f"  coref {min(i + 8, len(data.docs))}/{len(data.docs)}", flush=True)
        rows = [[[(x.start, x.end, round(x.confidence, 4), x.prev) for x in c] for c in d] for d in out]
        path.write_text(json.dumps({"seconds": took, "clusters": rows}))
    blob = json.loads(path.read_text())
    return [
        [[Mention(a, b, p, tuple(prev) if prev else None) for a, b, p, prev in c] for c in d] for d in blob["clusters"]
    ], blob["seconds"]


class Cached:
    """Embeds each distinct text once across all systems."""

    def __init__(self, embedder: Embedder) -> None:
        self.e, self.path = embedder, ds.CACHE / f"emb-{embedder.name.replace('/', '_')}.npz"
        self.have: dict[str, np.ndarray] = {}
        if self.path.exists():
            z = np.load(self.path)
            self.have = dict(zip(z["k"].tolist(), z["v"], strict=True))

    def __call__(self, texts: list[str]) -> np.ndarray:
        keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
        todo = {k: t for k, t in zip(keys, texts, strict=True) if k not in self.have}
        items = list(todo.items())
        for i in range(0, len(items), 512):
            part = items[i : i + 512]
            for (k, _), v in zip(part, self.e.documents([t for _, t in part]), strict=True):
                self.have[k] = v
            print(f"  embedded {min(i + 512, len(items))}/{len(items)}", flush=True)
        if items:
            np.savez(self.path, k=np.array(list(self.have)), v=np.stack(list(self.have.values())))
        return np.stack([self.have[k] for k in keys])


def replace_in_place(text: str, c: Chunk) -> str:
    """The risky alternative: overwrite the reference inside the text."""
    out, pos = "", c.start
    for x in sorted((x for x in c.links if c.start <= x.ref_start and x.ref_end <= c.end), key=lambda x: x.ref_start):
        if x.ref_start >= pos:
            out += text[pos : x.ref_start] + text[x.ant_start : x.ant_end]
            pos = x.ref_end
    return out + text[pos : c.end]


def systems(data: ds.Dataset) -> dict[str, list[tuple[str, str, str, str]]]:
    """name -> per chunk (body, woven terms, breadcrumb, notes)."""
    flat = [(d, i, c) for d in data.docs for i, c in enumerate(d.chunks)]
    raw = [d.text[c.start : c.end] for d, _, c in flat]
    woven = [(terms(d.text, c), notes(d.text, c)) for d, _, c in flat]
    prev = [d.text[d.chunks[i - 1].start : d.chunks[i - 1].end] if i else "" for d, i, _ in flat]
    both = [(r, t, d.title, n) for r, (t, n), (d, _, _) in zip(raw, woven, flat, strict=True)]
    return {
        "plain": [(r, "", "", "") for r in raw],
        "previous chunk added": [(f"{p}\n\n{r}".strip(), "", "", "") for p, r in zip(prev, raw, strict=True)],
        "in-place replacement": [(replace_in_place(d.text, c), "", "", "") for d, _, c in flat],
        "weave": [(r, t, "", n) for r, (t, n) in zip(raw, woven, strict=True)],
        "title": [(r, "", d.title, "") for r, (d, _, _) in zip(raw, flat, strict=True)],
        "title + weave": both,
        "title + weave" + SINGLE: both,
    }


def score(ranked: list[int], gold: set[int]) -> dict[str, float]:
    first = next((r for r, i in enumerate(ranked[:10], 1) if i in gold), None)
    return {**{f"R@{k}": float(any(i in gold for i in ranked[:k])) for k in K}, "MRR@10": 1 / first if first else 0.0}


def mean(rows: list[dict[str, float]]) -> dict[str, float]:
    return {m: round(100 * float(np.mean([r[m] for r in rows])), 1) for m in rows[0]} if rows else {}


def paired_ci(a: list[dict], b: list[dict], metric: str, n: int = 4000) -> list[float]:
    """95% paired bootstrap interval of b - a, in points."""
    d = np.array([y[metric] - x[metric] for x, y in zip(a, b, strict=True)])
    idx = np.random.default_rng(0).integers(0, len(d), (n, len(d)))
    return [round(100 * float(v), 1) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["squad", "nq", "synthetic"])
    ap.add_argument("--queries", type=int, default=1500)
    ap.add_argument("--articles", type=int, default=300)
    ap.add_argument("--rerank", type=int, default=0, help="also rerank this many questions, half of them hard")
    ap.add_argument("--embed-model", default=Settings().embed_model)
    args = ap.parse_args()
    cfg = Settings()
    data = {
        "squad": lambda: ds.squad(args.queries), "nq": lambda: ds.nq(args.articles), "synthetic": ds.synthetic,
    }[args.dataset]()  # fmt: skip

    clusters, coref_s = clusters_for(data, cfg.coref_model)
    for d, c in zip(data.docs, clusters, strict=True):
        weave(d.text, d.chunks, c, cfg.min_confidence, cfg.max_links)
    base = np.cumsum([0] + [len(d.chunks) for d in data.docs])
    gold = [{int(base[d]) + i for d, i in q.gold} for q in data.queries]
    n_chunks = int(base[-1])
    linked = sum(bool(c.links) for d in data.docs for c in d.chunks)
    chars = sum(len(d.text) for d in data.docs)
    print(f"{data.name}: {len(data.docs)} docs, {n_chunks} chunks ({linked} with links), {len(gold)} queries")

    # Model-free hard slice: the query names the topic, the answer chunk does not.
    flat = [d.text[c.start : c.end] for d in data.docs for c in d.chunks]
    gap = []
    for n, q in enumerate(data.queries):
        asked = set(re.findall(r"\w+", q.text.lower()))
        topic = ds.title_words(data.docs[next(iter(q.gold))[0]].title) & asked
        gap.append(bool(topic) and all(topic - set(re.findall(r"\w+", flat[g].lower())) for g in gold[n]))

    embedder = Embedder(args.embed_model)
    embed = Cached(embedder)
    qv = embed([cfg.embed_query_prefix + q.text for q in data.queries])
    report: dict = {
        "dataset": data.name, "documents": len(data.docs), "characters": chars, "chunks": n_chunks,
        "chunks_with_links": linked, "queries": len(gold), "hard_queries": sum(gap), "embed_model": args.embed_model,
        "coref_chars_per_second": round(chars / coref_s) if coref_s else None, "systems": {},
    }  # fmt: skip
    per_query, fused_by, lanes_by = {}, {}, {}
    for name, lanes in systems(data).items():
        index = VectorIndex(embedder.dim)
        bodies, _, crumbs, note = zip(*lanes, strict=True)
        if name.endswith(SINGLE):
            vectors = embed([embed_text(*x) for x in zip(bodies, crumbs, note, strict=True)])
        else:
            vectors = chunk_vectors(embed, bodies, crumbs, note)
        index.add(range(n_chunks), vectors)
        db = sqlite3.connect(":memory:")
        db.execute(
            "CREATE VIRTUAL TABLE fts USING fts5(body,woven,crumbs,tokenize='porter unicode61 remove_diacritics 2')"
        )
        db.executemany("INSERT INTO fts(rowid,body,woven,crumbs) VALUES(?,?,?,?)",
                       [(i, b, t, c) for i, (b, t, c, _) in enumerate(lanes)])  # fmt: skip
        rows, fused_all = {"dense": [], "keyword": [], "hybrid": []}, []
        for q, v, g in zip(data.queries, qv, gold, strict=True):
            dense = [i for i, _ in index.search(v, cfg.candidates)]
            kw = [r[0] for r in db.execute(
                "SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts,?,?,?), rowid LIMIT ?",
                (fts_query(q.text), *BM25_WEIGHTS, cfg.candidates))]  # fmt: skip
            fused = [i for i, _ in rrf([dense, kw], cfg.rrf_k)]
            fused_all.append(fused)
            for mode, ranked in (("dense", dense), ("keyword", kw), ("hybrid", fused)):
                rows[mode].append(score(ranked, g))
        per_query[name], fused_by[name], lanes_by[name] = rows, fused_all, lanes
        entry = {m: mean(r) for m, r in rows.items()}
        entry["hybrid_hard"] = mean([r for r, x in zip(rows["hybrid"], gap, strict=True) if x])
        report["systems"][name] = entry
        print(f"{name:22s} hybrid {entry['hybrid']}  hard {entry['hybrid_hard']}", flush=True)

    hard = [i for i, x in enumerate(gap) if x]
    report["gain"] = {}
    for a, b in (
        ("plain", "weave"),
        ("title", "title + weave"),
        ("plain", "title + weave"),
        ("in-place replacement", "weave"),
    ):
        ra, rb = per_query[a]["hybrid"], per_query[b]["hybrid"]
        report["gain"][f"{b} vs {a}"] = {
            m: {"all_ci95": paired_ci(ra, rb, m),
                "hard_ci95": paired_ci([ra[i] for i in hard], [rb[i] for i in hard], m) if hard else None}
            for m in ("R@1", "R@5", "MRR@10")
        }  # fmt: skip

    if args.rerank:
        rr = Reranker(cfg.rerank_model)
        # Up to half of the budget goes to hard questions; a random sample has too few.
        order = np.random.default_rng(1).permutation(len(gold)).tolist()
        pick = [i for i in order if gap[i]][: args.rerank // 2]
        pick += [i for i in order if not gap[i]][: args.rerank - len(pick)]
        report["rerank"] = {"queries": len(pick), "hard_queries": sum(gap[i] for i in pick)}

        judged: dict[str, list[dict[str, float]]] = {}

        # The last three rows share their candidates: what should the judge read?
        def first(body: str, crumbs: str, note: str) -> str:
            return f"{crumbs}\n[{note}]\n{body}" if note else embed_text(body, crumbs, "")

        for label, sys_name, read in (
            ("plain; judge reads text", "plain", embed_text),
            ("weave; judge reads notes after text", "weave", embed_text),
            ("title; judge reads title + text", "title", embed_text),
            ("title + weave; judge reads raw text only", "title + weave", lambda b, c, n: b),
            ("title + weave; judge reads notes after text", "title + weave", embed_text),
            ("title + weave; judge reads notes before text", "title + weave", first),
        ):
            rows, t = [], time.perf_counter()
            for i in pick:
                cand, lanes = fused_by[sys_name][i][: cfg.rerank_top], lanes_by[sys_name]
                texts = [read(lanes[c][0], lanes[c][2], lanes[c][3]) for c in cand]
                s = rr.score(data.queries[i].text, texts)
                rows.append(score([cand[j] for j in np.argsort(-s, kind="stable")], gold[i]))
            judged[label] = rows
            report["rerank"][label] = {
                "other": mean([r for r, i in zip(rows, pick, strict=True) if not gap[i]]),
                "hard": mean([r for r, i in zip(rows, pick, strict=True) if gap[i]]),
                "ms_per_query": round(1000 * (time.perf_counter() - t) / len(pick)),
            }  # fmt: skip
            print(label, report["rerank"][label], flush=True)
        for a, b in (
            ("plain; judge reads text", "weave; judge reads notes after text"),
            ("title; judge reads title + text", "title + weave; judge reads notes after text"),
            ("title + weave; judge reads raw text only", "title + weave; judge reads notes after text"),
        ):
            pairs = [(x, y) for x, y, i in zip(judged[a], judged[b], pick, strict=True) if gap[i]]
            ci = {m: paired_ci([x for x, _ in pairs], [y for _, y in pairs], m) for m in ("R@1", "R@3", "MRR@10")}
            report["rerank"][f"hard_ci95: {b} vs {a}"] = ci
            print(b, "vs", a, ci, flush=True)

    OUT.mkdir(exist_ok=True)
    (OUT / f"retrieval-{args.dataset}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
