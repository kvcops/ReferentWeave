"""How often is a finished note right? Measured on novels, far away from Wikipedia.

GAP scores the reference model. This scores the product: the notes that are left
after weaving, compared with the human coreference chains of LitBank.

    uv run --with pyarrow python bench/links.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import datasets as ds
from retrieval import OUT, clusters_for

from referentweave.chunk import chunk
from referentweave.config import Settings
from referentweave.parse import markdown
from referentweave.weave import PRONOUNS, weave


def labelled_part(row: dict) -> str:
    """The file holds the whole novel; only its opening is labelled."""
    text, pos = row["original_text"], 0
    for tok in (t for sent in row["sentences"] for t in sent):
        at = text.find(tok, pos, pos + 400)
        pos = at + len(tok) if at >= 0 else pos
    return text[:pos]


def gold_spans(text: str, row: dict) -> list[set[tuple[int, int]]]:
    """LitBank chains as character ranges of our canonical text."""
    where, pos = [], 0
    for sent in row["sentences"]:
        line = []
        for tok in sent:
            at = text.find(tok, pos, pos + 400)
            if at >= 0:
                pos = at + len(tok)
                line.append((at, pos))
            else:
                line.append(None)
        where.append(line)
    chains = []
    for chain in row["coref_chains"]:
        spans = set()
        for s, a, b in chain:
            if b < len(where[s]) and where[s][a] and where[s][b]:
                spans.add((where[s][a][0], where[s][b][1]))
        chains.append(spans)
    return chains


def main(show: int = 0) -> None:
    cfg = Settings()
    rows = ds.litbank()
    docs = []
    for r in rows:
        p = markdown(labelled_part(r), strict=False)
        docs.append(ds.Doc(r["doc_name"], p.text, chunk(p.text, p.blocks)))
    data = ds.Dataset("LitBank", docs)
    clusters, _ = clusters_for(data, cfg.coref_model)
    n: Counter[str] = Counter()
    wrong = []
    bins: dict[float, Counter] = defaultdict(Counter)
    kinds: dict[str, Counter] = defaultdict(Counter)
    for d, c, r in zip(docs, clusters, rows, strict=True):
        weave(d.text, d.chunks, c, cfg.min_confidence, cfg.max_links)
        chains = gold_spans(d.text, r)
        owner = {s: i for i, ch in enumerate(chains) for s in ch}
        for x in (x for ch in d.chunks for x in ch.links if x.kind != "table_header"):
            n["notes"] += 1
            chain = owner.get((x.ref_start, x.ref_end))
            if chain is None:
                n["not labelled"] += 1  # LitBank marks people, places and similar, not "the idea"
                continue
            n["scored"] += 1
            # "William" and "William, a boy of seven" are the same answer: compare where they start.
            good = any(abs(x.ant_start - a) <= 5 and min(x.ant_end, b) > max(x.ant_start, a) for a, b in chains[chain])
            bins[min(0.95, int(x.confidence * 20) / 20)][good] += 1
            kinds["pronoun" if d.text[x.ref_start : x.ref_end].lower() in PRONOUNS else "phrase"][good] += 1
            n["right"] += good
            if not good:
                real = [d.text[a:b][:40] for a, b in sorted(chains[chain])[:4]]
                ref, ant = d.text[x.ref_start : x.ref_end], d.text[x.ant_start : x.ant_end]
                wrong.append((d.title, ref, ant, round(x.confidence, 2), real))
    report = {"novels": len(docs), **n, "precision": round(100 * n["right"] / max(1, n["scored"]), 1)}
    for key, table in (("by_confidence", bins), ("by_reference", kinds)):
        report[key] = {
            str(k): {"n": v.total(), "right": round(100 * v[True] / v.total(), 1)} for k, v in sorted(table.items())
        }
    print(json.dumps(report, indent=1))
    for w in wrong[:: max(1, len(wrong) // show)] if show else []:
        print(w)
    (OUT / "links-litbank.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
