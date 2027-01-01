"""Real public datasets, downloaded on demand into bench/cache."""

from __future__ import annotations

import csv
import json
import random
import re
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from referentweave.chunk import chunk
from referentweave.text import canonicalize
from referentweave.types import Block, Chunk

CACHE = Path(__file__).parent / "cache"
SQUAD = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
NQ = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip"
GAP = "https://raw.githubusercontent.com/google-research-datasets/gap-coreference/master/gap-{}.tsv"


@dataclass
class Doc:
    title: str
    text: str
    chunks: list[Chunk]


@dataclass
class Query:
    text: str
    gold: set[tuple[int, int]]  # (doc, chunk)


@dataclass
class Dataset:
    name: str
    docs: list[Doc]
    queries: list[Query] = field(default_factory=list)


def fetch(url: str) -> Path:
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        part = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)
    return path


def squad(n_queries: int, seed: int = 7) -> Dataset:
    """Wikipedia articles, chunked by our chunker. Gold = chunk holding the answer span."""
    data = json.loads(fetch(SQUAD).read_text())["data"]
    docs, pool = [], []
    for d, art in enumerate(data):
        text, blocks, where = "", [], []
        for p in art["paragraphs"]:
            body = canonicalize(p["context"])
            if text:
                text += "\n\n"
            where.append((len(text), body == p["context"]))
            blocks.append(Block("text", len(text), len(text) + len(body)))
            text += body
        chunks = chunk(text, blocks)
        for p, (base, same) in zip(art["paragraphs"], where, strict=True):
            for qa in p["qas"]:
                if not same:
                    continue  # offsets would not be exact
                starts = {base + a["answer_start"] for a in qa["answers"]}
                gold = {(d, i) for i, c in enumerate(chunks) for s in starts if c.start <= s < c.end}
                if gold:
                    pool.append(Query(qa["question"].strip(), gold))
        docs.append(Doc(art["title"].replace("_", " "), text, chunks))
    random.Random(seed).shuffle(pool)
    return Dataset("SQuAD v1.1", docs, pool[:n_queries])


def nq(n_articles: int, seed: int = 7) -> Dataset:
    """Natural Questions (BEIR): real Google queries, human-marked Wikipedia passages.

    Passages are used exactly as published, so relevance labels stay valid.
    """
    small = CACHE / "nq_articles.json"
    if not small.exists():
        _nq_extract(small)
    blob = json.loads(small.read_text())
    arts = [a for a in blob["articles"] if 5 <= len(a[1]) <= 60]
    random.Random(seed).shuffle(arts)
    docs, where = [], {}
    for d, (title, passages) in enumerate(arts[:n_articles]):
        text, chunks = "", []
        for i, (pid, body) in enumerate(passages):
            body = canonicalize(body)
            text += "\n\n" if text else ""
            chunks.append(Chunk(len(text), len(text) + len(body)))
            text += body
            where[pid] = (d, i)
        docs.append(Doc(title, text, chunks))
    queries = []
    for qid, rel in blob["rel"].items():
        gold = {where[r] for r in rel if r in where}
        if gold and len(gold) == len(rel):
            queries.append(Query(blob["queries"][qid], gold))
    return Dataset("Natural Questions", docs, queries)


def _nq_extract(out: Path) -> None:
    with zipfile.ZipFile(fetch(NQ)) as z:
        rel = defaultdict(list)
        with z.open("nq/qrels/test.tsv") as f:
            for r in csv.DictReader((x.decode() for x in f), delimiter="\t"):
                rel[r["query-id"]].append(r["corpus-id"])
        with z.open("nq/queries.jsonl") as f:
            queries = {(o := json.loads(x))["_id"]: o["text"] for x in f}
        need = {d for s in rel.values() for d in s}
        arts, cur, hit = [], None, False
        with z.open("nq/corpus.jsonl") as f:
            for x in f:  # passages of one article are consecutive
                o = json.loads(x)
                if cur is None or cur[0] != o["title"]:
                    if hit:
                        arts.append(cur)
                    cur, hit = [o["title"], []], False
                cur[1].append([o["_id"], o["text"]])
                hit |= o["_id"] in need
        if hit:
            arts.append(cur)
    out.write_text(json.dumps({"articles": arts, "queries": queries, "rel": rel}))


def synthetic() -> Dataset:
    """The project's original 20 pronoun-heavy mini documents. A demo, not evidence."""
    docs, queries = [], []
    for d, item in enumerate(json.loads((Path(__file__).parent / "synthetic.json").read_text())):
        text, chunks = "", []
        for body in item["chunks"]:
            text += "\n\n" if text else ""
            chunks.append(Chunk(len(text), len(text) + len(body)))
            text += body
        docs.append(Doc(item["title"], text, chunks))
        queries += [Query(q["query"], {(d, q["target"])}) for q in item["queries"]]
    return Dataset("Synthetic (20 docs)", docs, queries)


def gap(split: str) -> list[dict[str, str]]:
    with fetch(GAP.format(split)).open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def title_words(title: str) -> set[str]:
    stop = {"the", "a", "an", "of", "and", "in", "on", "for", "to", "s", "film", "series", "song", "season", "tv"}
    return {w for w in re.findall(r"\w+", title.lower()) if w not in stop}
