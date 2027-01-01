import threading

import numpy as np
import pytest

from referentweave.gate import Gate
from referentweave.search import rrf
from referentweave.store import Conflict, Store, fts_query
from referentweave.types import Block, Chunk, Link, Parsed
from referentweave.vectors import VectorIndex


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "x.db")
    yield s
    s.close()


def fill(store, name="a.md", text="Project Odyssey flew. It broke \U0001f9f5 badly.", fp="f"):
    doc, _ = store.create(name, name, b"raw")
    for state in ("parsing", "resolving", "indexing"):
        assert store.move(doc, state)
    store.save_parsed(doc, Parsed(text, [Block("text", 0, len(text))], "T", None))
    c = Chunk(22, len(text), links=[Link(22, 24, 0, 15, 0.9)])
    new, old = store.publish(doc, text, [c], ["T"], ["It = Project Odyssey"], ["Project Odyssey"],
                             np.eye(1, 4, dtype=np.float32), fp, {})  # fmt: skip
    return doc, new, old


def test_source_text_is_stored_untouched_and_note_is_separate(store):
    _, (cid,), _ = fill(store)
    c = store.chunks([cid])[cid]
    assert c["text"] == "It broke \U0001f9f5 badly."
    assert (c["links"][0]["ref"], c["links"][0]["ant"]) == ("It", "Project Odyssey")
    assert [i for i, _ in store.keyword("odyssey", 5)] == [cid]  # found through the woven lane


def test_same_bytes_twice_is_one_document(store):
    a, first = store.create("a", "h", b"x")
    b, second = store.create("b", "h", b"x")
    assert a == b and first and not second


def test_illegal_moves_are_refused(store):
    doc, _ = store.create("a", "h", b"x")
    assert not store.move(doc, "ready")
    assert not store.move(doc, "indexing")
    assert store.move(doc, "cancelled")
    assert not store.move(doc, "parsing")
    assert store.move(doc, "queued")
    assert not store.move("nope", "queued")


def test_publish_after_delete_writes_nothing(store):
    doc, _ = store.create("a", "h", b"x")
    for s in ("parsing", "resolving", "indexing"):
        store.move(doc, s)
    store.delete(doc)
    with pytest.raises(Conflict):
        store.publish(doc, "t", [Chunk(0, 1)], [""], [""], [""], np.eye(1, 4), "f", {})
    assert store.vectors(4)[0] == []


def test_failed_publish_rolls_back_everything(store):
    doc, _ = store.create("a", "h", b"x")
    for s in ("parsing", "resolving", "indexing"):
        store.move(doc, s)
    with pytest.raises(IndexError):
        store.publish(doc, "ab", [Chunk(0, 1), Chunk(1, 2)], ["", ""], ["", ""], ["", ""], np.eye(1, 4), "f", {})
    assert store.vectors(4)[0] == [] and store.keyword("a", 5) == []
    assert store.document(doc)["status"] == "indexing"


def test_delete_removes_chunks_links_and_keywords_and_ids_are_not_reused(store):
    doc, new, _ = fill(store)
    assert store.delete(doc) == new
    assert store.keyword("odyssey", 5) == [] and store.delete(doc) is None
    _, again, _ = fill(store)
    assert again[0] > new[0]


def test_recover_requeues_interrupted_and_outdated_documents(store):
    ready, _, _ = fill(store, "old.md", fp="old")
    fine, _, _ = fill(store, "new.md", fp="new")
    stuck, _ = store.create("s", "s", b"x")
    store.move(stuck, "parsing")
    assert set(store.recover("new")) == {ready, stuck}
    assert store.document(fine)["status"] == "ready"
    assert store.document(ready)["chunks"] == 0  # vectors of another model are gone


def test_reopen_keeps_data_and_other_schema_is_refused(tmp_path):
    s = Store(tmp_path / "x.db")
    fill(s)
    s.close()
    s = Store(tmp_path / "x.db")
    assert len(s.documents()) == 1
    s._db.execute("PRAGMA user_version=99")
    s.close()
    with pytest.raises(RuntimeError, match="v99"):
        Store(tmp_path / "x.db")


@pytest.mark.parametrize(
    "q",
    ['"', "a AND", "NEAR(", "body:x*", "it's -- ; DROP TABLE fts", "(((", "\x00", "\U0001f9f5", "___", "C++ & C#", "^"],
)
def test_any_query_is_safe(store, q):
    fill(store)
    store.keyword(q, 5)


def test_query_keeps_stopwords_only_when_nothing_else_is_left():
    assert fts_query("What is the SLA?") == '"sla"'
    assert fts_query("who is it") == '"who" OR "is" OR "it"'
    assert fts_query("?!") == ""


def unit(n, d=32, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.mark.parametrize("threshold", [10**9, 1])
def test_vector_search_matches_brute_force_after_changes(threshold):
    x = unit(3000)
    v = VectorIndex(32, ann_threshold=threshold, oversample=20)
    for i in range(0, 3000, 700):
        ids = range(i + 1, min(i + 700, 3000) + 1)
        v.add(ids, x[i : i + 700])
    gone = np.arange(5, 2900, 3)
    v.remove(gone)
    keep = np.setdiff1d(np.arange(1, 3001), gone)
    assert len(v) == len(keep)
    hits = total = 0
    for q in unit(20, seed=9):
        want = set(keep[np.argsort(-(x[keep - 1] @ q))[:10]].tolist())
        got = {i for i, _ in v.search(q, 10)}
        assert not got & set(gone.tolist())
        hits, total = hits + len(got & want), total + 10
    assert hits / total >= (1.0 if threshold > 1 else 0.95)


def test_vector_edge_cases():
    v = VectorIndex(4)
    assert v.search(np.ones(4), 5) == []
    v.add([1, 2], np.eye(2, 4))
    assert len(v.search(np.ones(4), 50)) == 2
    assert v.search(np.ones(4), 5, np.array([], np.int64)) == []
    assert [i for i, _ in v.search(np.ones(4), 5, np.array([2, 99]))] == [2]
    for ids, m in (([2], np.eye(1, 4)), ([3], np.eye(1, 5)), ([3], np.full((1, 4), np.nan)), ([4, 4], np.eye(2, 4))):
        with pytest.raises(ValueError):
            v.add(ids, m)
    v.remove([1, 2, 77])
    assert v.search(np.ones(4), 5) == [] and len(v) == 0


def test_readers_never_see_a_torn_index():
    v, x, errors, stop = VectorIndex(32), unit(4000), [], threading.Event()

    def read():
        while not stop.is_set():
            for i, s in v.search(x[0], 5):
                if abs(float(x[i - 1] @ x[0]) - s) > 1e-4:
                    errors.append(i)

    threads = [threading.Thread(target=read) for _ in range(3)]
    [t.start() for t in threads]
    for i in range(0, 4000, 50):
        v.add(range(i + 1, i + 51), x[i : i + 50])
        v.remove(range(i + 10, i + 40))
    stop.set()
    [t.join() for t in threads]
    assert not errors


def test_rrf_is_deterministic():
    assert [i for i, _ in rrf([[1, 2, 3], [3, 2, 1]])] == [1, 3, 2]
    assert rrf([[], []]) == []


def test_gate_lets_questions_pass_waiting_ingestion():
    g, order, started = Gate(), [], threading.Event()

    def work(kind, name):
        with getattr(g, kind)():
            order.append(name)

    with g.background():
        ts = [threading.Thread(target=work, args=("background", "ingest"))]
        ts[0].start()
        started.wait(0.05)
        ts.append(threading.Thread(target=work, args=("urgent", "question")))
        ts[1].start()
        started.wait(0.05)
    [t.join(5) for t in ts]
    assert order == ["question", "ingest"]


def test_chunk_vectors_average_only_chunks_with_notes():
    from referentweave.search import chunk_vectors

    table = {"a": [1, 0], "b": [0, 1], "T\na": [1, 0]}
    calls = []

    def embed(texts):
        calls.append(list(texts))
        return np.array([table.get(t, [0, 1]) for t in texts], np.float32)

    out = chunk_vectors(embed, ["a", "b"], ["T", ""], ["It = x", ""])
    assert np.allclose(out, [[2**-0.5, 2**-0.5], [0, 1]])
    assert len(calls[1]) == 1  # the chunk without notes is not embedded twice
    opposite = chunk_vectors(
        lambda t: np.array([[1, 0]] if "[R" not in t[0] else [[-1, 0]], np.float32), ["a"], [""], ["n"]
    )
    assert np.isfinite(opposite).all()
