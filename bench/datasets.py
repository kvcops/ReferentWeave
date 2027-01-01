"""Real public datasets, downloaded on demand into bench/cache."""

from __future__ import annotations

import csv
import json
import random
import re
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from referentweave.chunk import chunk
from referentweave.parse import markdown
from referentweave.text import canonicalize
from referentweave.types import Block, Chunk

CACHE = Path(__file__).parent / "cache"
SQUAD = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
NQ = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip"
HF = "https://huggingface.co/datasets/"
QASPER = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
CUAD = HF + "theatticusproject/cuad/resolve/main/CUAD_v1/CUAD_v1.json"
LITBANK = HF + "coref-data/litbank_raw/resolve/main/split_{}/test-00000-of-00001.parquet"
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


def fetch(url: str, name: str = "") -> Path:
    path = CACHE / (name or url.rsplit("/", 1)[1])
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


def qasper(n_docs: int, per_doc: int = 6, seed: int = 7) -> Dataset:
    """Research papers. Questions by NLP readers, evidence paragraphs marked by annotators."""
    with tarfile.open(fetch(QASPER)) as z:
        f = z.extractfile("qasper-dev-v0.3.json")
        assert f is not None
        papers = list(json.load(f).values())
    random.Random(seed).shuffle(papers)
    docs, queries = [], []
    for p in papers[:n_docs]:
        parts, last = [], ()
        for sec in p["full_text"]:
            names = tuple(x.strip() for x in (sec["section_name"] or "").split(":::") if x.strip())
            parts += [f"{'#' * min(6, i + 2)} {x}" for i, x in enumerate(names) if names[: i + 1] != last[: i + 1]]
            last = names
            parts += [x for x in sec["paragraphs"] if x.strip()]
        doc = markdown("\n\n".join(parts))
        chunks = chunk(doc.text, doc.blocks)
        pool = []
        for q in p["qas"]:
            gold = set()
            for a in q["answers"]:
                for e in a["answer"]["evidence"]:
                    probe = canonicalize(e)[:120]
                    at = doc.text.find(probe) if len(probe) > 20 and not e.startswith("FLOAT SELECTED") else -1
                    if at >= 0:
                        end = at + len(canonicalize(e))
                        gold |= {(len(docs), i) for i, c in enumerate(chunks) if c.start < end and at < c.end}
            if gold:
                pool.append(Query(q["question"].strip(), gold))
        docs.append(Doc(p["title"], doc.text, chunks))
        queries += pool[:per_doc]
    return Dataset("QASPER (research papers)", docs, queries)


def cuad(n_docs: int, per_doc: int = 6, seed: int = 7, max_chars: int = 90_000) -> Dataset:
    """Commercial contracts filed with the SEC. Clauses marked by lawyers."""
    data = json.loads(fetch(CUAD).read_text())["data"]
    rng = random.Random(seed)
    rng.shuffle(data)
    docs, queries = [], []
    for d in data:
        raw = d["paragraphs"][0]
        if not 8_000 < len(raw["context"]) < max_chars:
            continue
        doc = markdown(raw["context"], strict=False)
        chunks = chunk(doc.text, doc.blocks)
        pool = []
        for q in raw["qas"]:
            name = q["question"].split('"')[1]
            if name in ("Document Name", "Parties"):
                continue
            gold = set()
            for a in q["answers"]:
                body = canonicalize(a["text"])
                at = doc.text.find(body) if len(body) > 20 else -1
                if at >= 0:
                    gold |= {(len(docs), i) for i, c in enumerate(chunks) if c.start < at + len(body) and at < c.end}
            if gold:
                pool.append(Query(q["question"].split("Details:")[-1].strip() or name, gold))
        rng.shuffle(pool)
        docs.append(Doc(d["title"], doc.text, chunks))
        queries += pool[:per_doc]
        if len(docs) == n_docs:
            break
    return Dataset("CUAD (contracts)", docs, queries)


def litbank(splits: int = 10) -> list[dict]:
    """100 novels, about 2,000 words each, with human coreference chains. Needs pyarrow."""
    import pyarrow.parquet as pq

    out = []
    for i in range(splits):
        cols = ["doc_name", "sentences", "coref_chains", "original_text"]
        out += pq.read_table(fetch(LITBANK.format(i), f"litbank-test-{i}.parquet"), columns=cols).to_pylist()
    return out
