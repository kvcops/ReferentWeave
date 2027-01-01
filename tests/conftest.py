from __future__ import annotations

import hashlib
import re
import time

import numpy as np
import pytest

from referentweave.config import Settings
from referentweave.engine import Engine
from referentweave.types import Mention


class FakeEmbedder:
    """Hashed bag of words: deterministic, no download, good enough to rank."""

    dim = 64

    def documents(self, texts, batch_size=32):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
            out[i] /= max(np.linalg.norm(out[i]), 1e-6)
        return out

    def query(self, text):
        return self.documents([text])[0]


class FakeReranker:
    def score(self, query, texts, batch_size=32):
        q = set(re.findall(r"\w{3,}", query.lower()))
        return np.array([len(q & set(re.findall(r"\w{3,}", t.lower()))) for t in texts], np.float32)


class FakeResolver:
    """Links every 'It' to the first 'Project X' in the text."""

    def __init__(self):
        self.delay = 0.0
        self.calls = 0
        self.fail: Exception | None = None

    def resolve(self, text, ranges=None, on_progress=None):
        self.calls += 1
        for i in range(10):
            if self.delay:
                time.sleep(self.delay / 10)
            if on_progress:
                on_progress(i / 10)
        if self.fail:
            raise self.fail
        name = re.search(r"Project \w+", text)
        its = [Mention(*m.span(), 0.95) for m in re.finditer(r"\bIt\b", text)]
        return [[Mention(*name.span()), *its]] if name and its else []


DOC = (
    b"# Plan\n\nProject Odyssey was launched in January. The aerospace division leads the work with four partner "
    b"companies and a yearly budget that the board approves each spring after a long public review of all goals.\n\n"
    b"## Later\n\nIt was delayed by six months because valves leaked.\n"
)


def until(check, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if value := check():
            return value
        time.sleep(0.01)
    raise AssertionError("timed out")


@pytest.fixture
def cfg(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path, chunk_chars=200, min_score=1.0)


@pytest.fixture
def make_engine(cfg):
    made = []

    def make(config=None, **kw):
        parts = {"embedder": FakeEmbedder(), "reranker": FakeReranker(), "resolver": FakeResolver(), **kw}
        e = Engine(config or cfg, **parts)
        made.append(e)
        return e

    yield make
    for e in made:
        e.stop()


@pytest.fixture
def engine(make_engine):
    e = make_engine()
    e.start()
    assert e.wait_ready(10)
    return e


@pytest.fixture
def finished(engine):
    def wait(doc_id, state="ready"):
        return until(lambda: (d := engine.store.document(doc_id)) and d["status"] == state and d)

    return wait
