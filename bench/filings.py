"""The whole product on raw PDFs: company filings and questions from financial analysts.

FinanceBench names the page that holds the evidence. Files go in exactly as
published, through the parser, the worker, the database and the search. All
filings are searched together, several years of one company included.

    uv run python bench/filings.py
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
import tempfile
import time
import urllib.request
from pathlib import Path

import datasets as ds
from retrieval import OUT, mean, score

from referentweave.config import Settings
from referentweave.engine import Engine

DATA = ds.HF + "PatronusAI/financebench/resolve/main/financebench_merged.jsonl"
FILES = (
    "3M_2018_10K 3M_2022_10K 3M_2023Q2_10Q AMD_2022_10K AMERICANEXPRESS_2022_10K BESTBUY_2023_10K BESTBUY_2024Q2_10Q "
    "AMCOR_2023_10K AMCOR_2023Q4_EARNINGS ULTABEAUTY_2023Q4_EARNINGS VERIZON_2022_10K MGMRESORTS_2022Q4_EARNINGS"
).split()


def words(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolver", choices=["neural", "off"], default="neural")
    args = ap.parse_args()
    rows = [json.loads(x) for x in ds.fetch(DATA).read_text().splitlines()]
    rows = [r for r in rows if r["doc_name"] in FILES]
    folder = ds.CACHE / "filings"
    folder.mkdir(exist_ok=True)
    for r in rows:
        path = folder / f"{r['doc_name']}.pdf"
        if not path.exists():
            req = urllib.request.Request(r["doc_link"], headers={"User-Agent": "Mozilla/5.0"})
            path.write_bytes(urllib.request.urlopen(req, timeout=60).read())

    with tempfile.TemporaryDirectory() as tmp:
        engine = Engine(Settings(data_dir=Path(tmp), resolver=args.resolver))
        engine.start()
        engine.wait_ready()
        t, name_of = time.perf_counter(), {}
        for name in sorted({r["doc_name"] for r in rows}):
            name_of[engine.submit(f"{name}.pdf", (folder / f"{name}.pdf").read_bytes())[0]] = name
        while any(d["status"] not in ("ready", "failed") for d in engine.store.documents()):
            time.sleep(0.5)
        took = time.perf_counter() - t
        docs = engine.store.documents()
        found: dict[str, list] = {"all filings, no reranker": [], "all filings": [], "right filing chosen": []}
        right_doc, times = [], []
        for r in rows:
            evidence = r["evidence"] if isinstance(r["evidence"], list) else ast.literal_eval(r["evidence"])
            pages = [(int(e["evidence_page_num"]) + 1, words(e["evidence_text_full_page"])) for e in evidence]
            own = [i for i, n in name_of.items() if n == r["doc_name"]]
            for label, scope, rerank in zip(found, (None, None, own), (False, True, True), strict=True):
                t = time.perf_counter()
                hits = engine.search(r["question"], 10, scope, rerank).hits
                if label == "all filings":
                    times.append(time.perf_counter() - t)
                    right_doc.append(name_of[hits[0].chunk["doc_id"]] == r["doc_name"])
                good = set()
                for h in hits:
                    w = words(h.chunk["text"])
                    near = (abs(h.chunk["page"] - p) <= 1 and len(w & text) >= 0.7 * len(w) for p, text in pages)
                    if name_of[h.chunk["doc_id"]] == r["doc_name"] and any(near):
                        good.add(h.chunk["id"])
                found[label].append(score([h.chunk["id"] for h in hits], good))
        engine.stop()
    report = {
        "filings": len(docs), "failed": sum(d["status"] == "failed" for d in docs),
        "pages": sum(d["pages"] or 0 for d in docs), "passages": sum(d["chunks"] for d in docs),
        "notes": sum(d["links"] for d in docs), "questions": len(rows), "resolver": args.resolver,
        "pages_per_second": round(sum(d["pages"] or 0 for d in docs) / took, 1),
        "first_hit_from_right_filing": round(100 * statistics.mean(right_doc), 1),
        "median_search_ms": round(1000 * statistics.median(times)),
        "page_found": {k: mean(v) for k, v in found.items()},
    }  # fmt: skip
    print(json.dumps(report, indent=2))
    (OUT / f"filings-{args.resolver}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
