"""The real weights. Run with: uv run pytest -m models"""

import pytest
from conftest import until

from referentweave.config import Settings
from referentweave.engine import Engine

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def coref():
    from referentweave.coref import CorefModel

    return CorefModel()


def read(text, clusters):
    return [[text[m.start : m.end] for m in c] for c in clusters]


def test_project_odyssey(coref):
    t = "Project Odyssey was launched by the aerospace division.\n\nIt was delayed by six months due to valve leaks."
    assert ["Project Odyssey", "It"] in read(t, coref.resolve(t))


@pytest.mark.parametrize("t", ["", " \n", "a", "It.", "!!! ???", "\U0001f9f5" * 50, "x" * 9000])
def test_odd_input(coref, t):
    coref.resolve(t)


def test_entity_spans_many_windows(coref):
    """Overlapping windows must join into one entity that runs through the whole article."""
    from pathlib import Path

    from referentweave.coref import CorefModel

    t = (Path(__file__).parent / "fixtures" / "black_death.txt").read_text(encoding="utf-8")
    for model in (coref, CorefModel(window=1500, overlap=500)):
        clusters = model.resolve(t)
        topic = max(clusters, key=len)
        names = [t[m.start : m.end].lower() for m in topic]
        assert any("black death" in n for n in names) and "it" in names
        assert topic[-1].start - topic[0].start > 0.7 * len(t)
        mentions = [(m.start, m.end) for c in clusters for m in c]
        assert len(mentions) == len(set(mentions))  # nobody is in two entities


def test_batching_does_not_change_the_answer(coref):
    docs = ["Maria Lopez runs Acme Corp. She founded it in 1999.", "The plant closed. It was old. " * 30, "Short one."]
    together = coref.resolve_many([(d, None) for d in docs])
    for d, got in zip(docs, together, strict=True):
        assert read(d, got) == read(d, coref.resolve(d))


def test_end_to_end(tmp_path):
    e = Engine(Settings(_env_file=None, data_dir=tmp_path, chunk_chars=200))
    e.start()
    assert e.wait_ready(300)
    try:
        body = (
            "Project Odyssey was officially launched by the aerospace division in January 2026. The mission's goal is "
            "to construct and deploy a next-generation orbital spacecraft.\n\n"
            "It was delayed by six months because fuel valves leaked in the main propulsion unit in ground tests.\n\n"
            "The cafeteria serves lunch from noon until two. Staff can book a table on the intranet every morning."
        )
        doc, _ = e.submit("plan.md", body.encode())
        until(lambda: e.store.document(doc)["status"] == "ready", 60)
        hit = e.search("Why was Project Odyssey delayed?", 1).hits[0].chunk
        assert "fuel valves leaked" in hit["text"] and "Project Odyssey" not in hit["text"]
        assert "It = Project Odyssey" in hit["notes"]
    finally:
        e.stop()
