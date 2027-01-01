import threading

import pytest
from conftest import DOC, FakeEmbedder, FakeResolver, until

from referentweave.engine import Busy, NotReady
from referentweave.llm import LLMError
from referentweave.store import Conflict


def test_pronoun_passage_is_found_by_name_and_text_is_unchanged(engine, finished):
    doc, created = engine.submit("plan.md", DOC)
    assert created
    info = finished(doc)
    assert info["links"] == 1 and info["progress"] == 1
    hit = engine.search("Why was Project Odyssey delayed?", 3).hits[0].chunk
    assert "It was delayed" in hit["text"] and "Odyssey" not in hit["text"]
    assert hit["notes"] == "It = Project Odyssey"
    assert hit["text"] in DOC.decode()


def test_duplicate_upload_returns_the_first(engine, finished):
    a, _ = engine.submit("a.md", DOC)
    finished(a)
    assert engine.submit("b.md", DOC) == (a, False)


def test_many_documents_keep_separate_chunks(engine, finished):
    """Version 1 numbered chunks from 1000 in every document, so they overwrote each other."""
    ids = [engine.submit(f"{i}.md", f"Topic{i} is special.\n\nMore on {i}.".encode())[0] for i in range(8)]
    for d in ids:
        finished(d)
    for i, d in enumerate(ids):
        assert engine.search(f"Topic{i}", 1).hits[0].chunk["doc_id"] == d


def test_bad_file_fails_and_retry_fails_again_cleanly(engine, finished):
    doc, _ = engine.submit("x.pdf", b"not pdf")
    assert "not a PDF" in finished(doc, "failed")["error"]
    engine.retry(doc)
    finished(doc, "failed")
    assert engine.submit("x.pdf", b"not pdf") == (doc, True)  # uploading again also retries


def test_error_then_retry_succeeds_without_parsing_again(make_engine):
    r = FakeResolver()
    r.fail = LLMError("The LLM endpoint is not reachable right now.")
    e = make_engine(resolver=r)
    e.start()
    e.wait_ready(5)
    doc, _ = e.submit("a.md", DOC)
    until(lambda: e.store.document(doc)["status"] == "failed")
    assert e.search("odyssey", 5).hits == []
    r.fail = None
    e.retry(doc)
    until(lambda: e.store.document(doc)["status"] == "ready")
    assert e.store.document(doc)["error"] is None
    with pytest.raises(KeyError):
        e.retry("nope")


@pytest.mark.parametrize("action", ["cancel", "delete"])
def test_stop_in_the_middle_of_work(engine, finished, action):
    engine.resolver.delay = 1.0
    doc, _ = engine.submit("a.md", DOC)
    until(lambda: (engine.store.document(doc) or {}).get("status") == "resolving")
    getattr(engine, action)(doc)
    engine.resolver.delay = 0
    other, _ = engine.submit("b.md", b"Other text about zebras.")
    finished(other)  # the worker survived and moved on
    state = engine.store.document(doc)
    assert state is None if action == "delete" else state["status"] == "cancelled"
    assert all(h.chunk["doc_id"] == other for h in engine.search("odyssey zebras", 5).hits)


def test_cancel_waiting_then_retry(engine, finished):
    engine.resolver.delay = 0.5
    first, _ = engine.submit("a.md", DOC)
    second, _ = engine.submit("b.md", b"Second one.")
    engine.cancel(second)
    with pytest.raises(Conflict):
        engine.cancel(second)
    finished(first)
    assert engine.store.document(second)["status"] == "cancelled"
    engine.resolver.delay = 0
    engine.retry(second)
    finished(second)
    with pytest.raises(Conflict):
        engine.cancel(second)


def test_same_file_can_come_back_after_delete(engine, finished):
    a, _ = engine.submit("a.md", DOC)
    finished(a)
    engine.delete(a)
    with pytest.raises(KeyError):
        engine.delete(a)
    b, created = engine.submit("a.md", DOC)
    assert created and b != a
    finished(b)


def test_restart_finishes_interrupted_work(make_engine, cfg):
    e = make_engine()  # never started: like a crash right after upload
    doc, _ = e.submit("a.md", DOC)
    e.store.move(doc, "parsing")
    e.stop()
    e2 = make_engine()
    e2.start()
    until(lambda: e2.store.document(doc)["status"] == "ready")
    assert len(e2.index) == e2.store.document(doc)["chunks"] > 0
    e2.stop()
    e3 = make_engine()
    e3.start()
    e3.wait_ready(5)
    assert e3.resolver.calls == 0 and e3.search("odyssey", 1).hits  # loaded, not rebuilt


def test_changed_settings_rebuild_the_index(make_engine, cfg):
    e = make_engine()
    e.start()
    e.wait_ready(5)
    doc, _ = e.submit("a.md", DOC)
    until(lambda: e.store.document(doc)["status"] == "ready")
    e.stop()
    e2 = make_engine(cfg.model_copy(update={"resolver": "off"}))
    e2.start()
    e2.wait_ready(5)  # outdated documents are queued again by now
    until(lambda: e2.store.document(doc)["status"] == "ready")
    assert e2.store.document(doc)["links"] == 0


def test_queue_limit_and_search_before_ready(make_engine, cfg):
    e = make_engine(cfg.model_copy(update={"max_queue": 1}))
    with pytest.raises(NotReady):
        e.search("x", 1)
    e.submit("a.md", b"one")
    with pytest.raises(Busy):
        e.submit("b.md", b"two")


def test_search_degrades_instead_of_failing(engine, finished):
    finished(engine.submit("a.md", DOC)[0])

    def boom(*a, **k):
        raise RuntimeError("out of memory")

    engine.searcher.embedder = type("E", (), {"query": boom})()
    res = engine.search("odyssey", 3)
    assert res.hits and "keywords only" in res.warnings[0]
    engine.searcher.reranker = type("R", (), {"score": boom})()
    assert len(engine.search("odyssey", 3).warnings) == 2


def test_scope_and_duplicates(engine, finished):
    a = engine.submit("a.md", b"The same zebra paragraph.")[0]
    b = engine.submit("b.md", b"The same  zebra paragraph.")[0]
    finished(a), finished(b)
    assert len(engine.search("zebra", 5).hits) == 1
    assert [h.chunk["doc_id"] for h in engine.search("zebra", 5, [b]).hits] == [b]
    assert engine.search("zebra", 5, []).hits == [] and engine.search("zebra", 5, ["ghost"]).hits == []
    assert engine.search("   ", 5).hits == []


def test_search_while_documents_come_and_go(engine):
    errors, stop = [], threading.Event()

    def ask():
        while not stop.is_set():
            try:
                engine.search("zebra number", 5)
            except Exception as e:
                errors.append(e)

    t = threading.Thread(target=ask)
    t.start()
    for i in range(12):
        d = engine.submit(f"{i}.md", f"Zebra number {i}.".encode())[0]
        if i % 2:
            engine.delete(d)
    until(lambda: engine.store.queued() == 0)
    stop.set()
    t.join()
    assert not errors
    assert len(engine.index) == sum(d["chunks"] for d in engine.store.documents()) == 6


def test_upload_during_model_loading_is_never_lost(make_engine):
    e = make_engine()
    real = e.store.recover

    def slow_recover(fp):
        found = real(fp)
        e.submit("late.md", DOC)  # arrives after the scan, before "ready"
        return found

    e.store.recover = slow_recover
    e.start()
    until(lambda: (d := e.store.documents()) and d[0]["status"] == "ready")


def test_worker_survives_a_storage_error(engine, finished):
    real, calls = engine.store.move, []

    def broken(doc_id, to, error=None):
        if to in ("parsing", "failed") and len(calls) < 2:
            calls.append(to)
            raise OSError("disk full")
        return real(doc_id, to, error)

    engine.store.move = broken
    engine.submit("a.md", DOC)
    until(lambda: len(calls) == 2)
    finished(engine.submit("b.md", b"Second file.")[0])


@pytest.mark.parametrize("how", ["cancel", "fail"])
def test_interrupted_reindex_keeps_the_old_index(make_engine, monkeypatch, how):
    r = FakeResolver()
    e = make_engine(resolver=r)
    e.start()
    e.wait_ready(5)
    doc, _ = e.submit("a.md", DOC)
    until(lambda: e.store.document(doc)["status"] == "ready")
    before = [h.chunk["id"] for h in e.search("odyssey", 5).hits]
    if how == "fail":
        r.fail = LLMError("The LLM endpoint is not reachable right now.")
        e.retry(doc)
        until(lambda: e.store.document(doc)["error"])
    else:
        with monkeypatch.context() as m:
            m.setattr(e._queue, "put", lambda _: None)  # the worker never gets to it
            e.retry(doc)
            e.cancel(doc)
    assert e.store.document(doc)["status"] == "ready"
    assert before and [h.chunk["id"] for h in e.search("odyssey", 5).hits] == before


def test_invalid_vectors_fail_the_document_and_not_the_next_start(make_engine, cfg):
    import numpy as np

    class Broken(FakeEmbedder):
        def documents(self, texts, batch_size=32):
            return np.full((len(texts), self.dim), np.nan, np.float32)

    e = make_engine(embedder=Broken())
    e.start()
    e.wait_ready(5)
    doc, _ = e.submit("a.md", DOC)
    until(lambda: e.store.document(doc)["status"] == "failed")
    e.stop()
    again = make_engine(cfg)
    again.start()
    assert again.wait_ready(5)


@pytest.mark.parametrize("seed", range(6))
def test_random_actions_never_leave_the_stores_out_of_step(make_engine, seed):
    """Upload, cancel, retry, delete and search at once, then compare all three indexes."""
    import random
    import time

    class Slow(FakeResolver):
        def resolve(self, text, ranges=None, on_progress=None):
            for i in range(3):
                time.sleep(0.002)
                if on_progress:
                    on_progress(i / 3)
            return super().resolve(text, ranges, on_progress)

    e = make_engine(resolver=Slow())
    e.start()
    e.wait_ready(5)
    errors = []

    def act(n):
        rng = random.Random(seed * 100 + n)
        for _ in range(60):
            k = rng.randrange(8)
            body = f"Project P{k} started.\n\nIt was delayed by {k} months.\n".encode() * (1 + k)
            ids = [d["id"] for d in e.store.documents()]
            try:
                what = rng.choice(["submit", "submit", "cancel", "retry", "delete", "search"])
                if what == "submit":
                    e.submit(f"{k}.md", body)
                elif what == "search":
                    for h in e.search(f"P{k} delayed", 5).hits:
                        assert h.chunk["text"]
                elif ids:
                    getattr(e, what)(rng.choice(ids))
            except (KeyError, Conflict, Busy):
                pass  # lost a race and was told so
            except Exception as x:
                errors.append(repr(x))

    threads = [threading.Thread(target=act, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
    until(lambda: all(d["status"] in ("ready", "failed", "cancelled") for d in e.store.documents()), 20)
    until(lambda: e._queue.empty())
    time.sleep(0.05)
    db = e.store._db
    chunks = {r[0] for r in db.execute("SELECT id FROM chunks")}
    snap = e.index._snap
    assert set(snap.ids[snap.alive].tolist()) == chunks
    assert {r[0] for r in db.execute("SELECT rowid FROM fts")} == chunks
    for d in e.store.documents():
        n = db.execute("SELECT count(*) FROM chunks WHERE doc_id=?", (d["id"],)).fetchone()[0]
        assert n == d["chunks"] and (d["status"] == "ready") == (n > 0), d
