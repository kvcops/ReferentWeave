"""How often is a note wrong? Measured on GAP: 8,908 human-labelled pronoun-name pairs from Wikipedia.

GAP asks whether a pronoun refers to name A, name B or neither. We ask the same
of our resolver and count a link as wrong when it points at the wrong name.

    uv run python bench/gap.py            # thresholds on dev, final numbers on test
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import datasets as ds

from referentweave.coref import CorefModel


def predictions(model: CorefModel, rows: list[dict[str, str]]) -> list[tuple[bool, bool, bool, bool, float]]:
    out = []
    for i in range(0, len(rows), 50):
        part = rows[i : i + 50]
        for r, clusters in zip(part, model.resolve_many([(r["Text"], None) for r in part]), strict=True):
            p = int(r["Pronoun-offset"])
            span = (p, p + len(r["Pronoun"]))
            mine = next((c for c in clusters if any((m.start, m.end) == span for m in c)), [])
            conf = next((m.confidence for m in mine if (m.start, m.end) == span), 0.0)

            def hit(name: str, mine=mine, r=r, span=span) -> bool:
                a = int(r[f"{name}-offset"])
                b = a + len(r[name])
                # GAP's snippet-context rule: the mention must cover the name.
                return any(
                    m.start < b and a < m.end and (m.start, m.end) != span and m.end - m.start <= (b - a) + 30
                    for m in mine
                )

            out.append((r["A-coref"] == "TRUE", r["B-coref"] == "TRUE", hit("A"), hit("B"), conf))
    return out


def score(preds, threshold: float) -> dict[str, float]:
    tp = fp = fn = 0
    for ga, gb, pa, pb, c in preds:
        for g, p in ((ga, pa), (gb, pb)):
            p = p and c >= threshold
            tp, fp, fn = tp + (g and p), fp + (p and not g), fn + (g and not p)
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"threshold": threshold, "precision": round(100 * prec, 1), "recall": round(100 * rec, 1),
            "f1": round(200 * prec * rec / max(1e-9, prec + rec), 1)}  # fmt: skip


def main() -> None:
    model = CorefModel()
    report = {}
    for split in ("development", "test"):
        rows = ds.gap(split)
        t = time.perf_counter()
        preds = predictions(model, rows)
        report[split] = {
            "examples": len(rows), "seconds": round(time.perf_counter() - t, 1),
            "scores": [score(preds, x) for x in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)],
        }  # fmt: skip
        print(split, json.dumps(report[split], indent=1))
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "gap.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
