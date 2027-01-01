"""Owns the models, the index and the background worker.

A document moves through ``queued -> parsing -> resolving -> indexing -> ready``.
Every move is a guarded database update, so delete, cancel, retry and crash can
happen at any moment without leaving half a document behind.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import queue
import threading
import time
from typing import Any

from . import weave as wv
from .chunk import chunk
from .config import Settings
from .llm import LLM, LLMError, LLMResolver
from .parse import ParseError, parse
from .search import Result, Searcher, chunk_vectors
from .store import Conflict, Store
from .vectors import VectorIndex

log = logging.getLogger(__name__)


class NotReady(RuntimeError):
    """Models are still loading, or failed to load."""


class Busy(RuntimeError):
    """The queue is full."""


class _Stopped(Exception):
    """The running document was cancelled, deleted, or the server is stopping."""


class Engine:
    def __init__(self, cfg: Settings, *, embedder=None, reranker=None, resolver=None) -> None:
        self.cfg = cfg
        self.store = Store(cfg.data_dir / "referentweave.db")
        self.embedder, self.reranker, self.resolver = embedder, reranker, resolver
        self.llm = (
            LLM(cfg.llm_base_url, cfg.llm_model, cfg.llm_api_key.get_secret_value() if cfg.llm_api_key else "",
                cfg.llm_timeout)
            if cfg.llm_enabled else None
        )  # fmt: skip
        self.searcher: Searcher | None = None
        self.index: VectorIndex | None = None
        self.state, self.state_error = "loading", ""
        self.version = 0  # grows on every visible change; the event stream watches it
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop = threading.Event()
        # The run in progress and its own stop signal. Cancel reaches this run only, so a
        # retry that follows at once starts clean. The state itself lives in the database.
        self._run: tuple[str, threading.Event] = ("", threading.Event())
        self._run_lock = threading.Lock()
        self._index_lock = threading.Lock()  # database commit and in-memory index move together
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()

    # -------------------------------------------------------------- lifecycle

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._main, name="weaver", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=60)
        if not self._thread or not self._thread.is_alive():
            self.store.close()

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ready.wait(timeout)

    def _main(self) -> None:
        delay = 5.0
        while not self._stop.is_set():
            try:
                self._load()
                break
            except Exception as e:
                log.exception("model loading failed")
                self.state, self.state_error = "error", f"Models could not be loaded ({type(e).__name__}). Retrying."
                self._touch()
                self._stop.wait(delay)
                delay = min(delay * 2, 120)
        while not self._stop.is_set():
            doc_id = self._queue.get()
            if doc_id is not None and not self._stop.is_set():
                try:
                    self._process(doc_id)
                except Exception:  # for example a full disk while writing the failure
                    log.exception("worker error on %s", doc_id)

    def _load(self) -> None:
        from .encoders import Embedder, Reranker

        c = self.cfg
        if self.embedder is None:
            self.embedder = Embedder(c.embed_model, c.device, query_prefix=c.embed_query_prefix)
        if self.reranker is None and c.rerank_top:
            self.reranker = Reranker(c.rerank_model, c.device)
        if self.resolver is None and c.resolver == "neural":
            from .coref import CorefModel

            self.resolver = CorefModel(c.coref_model, c.device)
        elif self.resolver is None and c.resolver == "llm":
            assert self.llm
            self.resolver = LLMResolver(self.llm)
        self.store.recover(c.fingerprint)
        index = VectorIndex(self.embedder.dim)
        index.add(*self.store.vectors(self.embedder.dim))
        self.index = index
        self.searcher = Searcher(
            self.store, index, self.embedder, self.reranker, c.candidates, c.rerank_top, c.rrf_k
        )  # fmt: skip
        self.state, self.state_error = "ready", ""
        self._ready.set()
        # Scan after the flag: an upload that arrived during loading is either seen
        # here or queued by submit(). Seen twice is fine, the second run stops at once.
        for doc_id in self.store.waiting():
            self._queue.put(doc_id)
        self._touch()

    def _touch(self) -> None:
        self.version += 1

    # --------------------------------------------------------------- commands

    def submit(self, name: str, data: bytes) -> tuple[str, bool]:
        if self.store.queued() >= self.cfg.max_queue:
            raise Busy("Too many documents are waiting. Try again in a moment.")
        doc_id, created = self.store.create(name, hashlib.sha256(data).hexdigest(), data)
        if created:
            # While models load, _load() picks up everything that is queued.
            if self._ready.is_set():
                self._queue.put(doc_id)
            self._touch()
        return doc_id, created

    def retry(self, doc_id: str) -> None:
        if self.store.document(doc_id) is None:
            raise KeyError(doc_id)
        if not self.store.move(doc_id, "queued"):
            raise Conflict("This document is already being processed.")
        if self._ready.is_set():
            self._queue.put(doc_id)
        self._touch()

    def cancel(self, doc_id: str) -> None:
        if self.store.document(doc_id) is None:
            raise KeyError(doc_id)
        with self._run_lock:
            if not self.store.move(doc_id, "cancelled"):
                raise Conflict("Only a waiting or running document can be cancelled.")
            self._halt(doc_id)
        self._touch()

    def delete(self, doc_id: str) -> None:
        with self._index_lock:
            ids = self.store.delete(doc_id)
            if ids is None:
                raise KeyError(doc_id)
            with self._run_lock:
                self._halt(doc_id)
            if self.index is not None:
                self.index.remove(ids)
        self._touch()

    def search(self, query: str, top_k: int, doc_ids: list[str] | None = None, rerank: bool = True) -> Result:
        if self.searcher is None:
            raise NotReady(self.state_error or "Models are still loading. This takes a minute on first start.")
        return self.searcher.search(query, top_k, doc_ids, rerank)

    # ----------------------------------------------------------------- worker

    def _halt(self, doc_id: str) -> None:
        running, stop = self._run
        if running == doc_id:
            stop.set()

    def _check(self, doc_id: str) -> None:
        running, stop = self._run
        if self._stop.is_set() or running != doc_id or stop.is_set():
            raise _Stopped

    def _fail(self, doc_id: str, message: str) -> None:
        """Record a failure, unless this run was cancelled and a new one may be waiting."""
        with self._run_lock:
            if not self._run[1].is_set():
                self.store.move(doc_id, "failed", message)

    def _enter(self, doc_id: str, state: str) -> None:
        self._check(doc_id)
        if not self.store.move(doc_id, state):
            raise _Stopped
        self._touch()

    def _process(self, doc_id: str) -> None:
        with self._run_lock:
            self._run = (doc_id, threading.Event())
        timings: dict[str, float] = {}
        last = [0.0]

        def report(value: float) -> None:
            self._check(doc_id)  # long model runs stay cancellable
            now = time.monotonic()
            if now - last[0] > 0.3:
                last[0] = now
                self.store.progress(doc_id, value)
                self._touch()

        @contextlib.contextmanager
        def timed(name: str):
            t = time.perf_counter()
            yield
            timings[name] = round(time.perf_counter() - t, 3)

        try:
            parsed = self.store.load_parsed(doc_id)
            if parsed is None:
                self._enter(doc_id, "parsing")
                src = self.store.source(doc_id)
                if src is None:
                    raise ParseError("The original file is no longer stored. Upload it again.")
                with timed("parse"):
                    parsed = parse(*src, max_pages=self.cfg.max_pages)
                self._check(doc_id)
                self.store.save_parsed(doc_id, parsed)
            text = parsed.text

            self._enter(doc_id, "resolving")
            chunks = chunk(text, parsed.blocks, self.cfg.chunk_chars)
            clusters = []
            if self.resolver is not None and self.cfg.resolver != "off":
                prose = [(b.start, b.end) for b in parsed.blocks if b.kind not in ("table", "code")]
                with timed("resolve"):
                    if prose:
                        clusters = self.resolver.resolve(text, prose, lambda p: report(0.05 + 0.45 * p))
                wv.weave(text, chunks, clusters, self.cfg.min_confidence, self.cfg.max_links)

            self._enter(doc_id, "indexing")
            crumbs = [wv.breadcrumb(text, c, parsed.title) for c in chunks]
            notes = [wv.notes(text, c) for c in chunks]
            terms = [wv.terms(text, c) for c in chunks]
            bodies = [text[c.start : c.end] for c in chunks]
            import numpy as np

            parts = []
            with timed("embed"):
                for i in range(0, len(bodies), 64):
                    part = slice(i, i + 64)
                    parts.append(chunk_vectors(self.embedder.documents, bodies[part], crumbs[part], notes[part]))
                    report(0.5 + 0.48 * min(1.0, (i + 64) / len(bodies)))
            vectors = np.concatenate(parts) if parts else np.empty((0, self.embedder.dim), np.float32)
            with self._index_lock:
                self._check(doc_id)
                new, old = self.store.publish(
                    doc_id, text, chunks, crumbs, notes, terms, vectors, self.cfg.fingerprint, timings
                )
                assert self.index is not None
                self.index.remove(old)
                self.index.add(new, vectors)
        except (_Stopped, Conflict):
            log.info("document %s stopped", doc_id)
        except (ParseError, LLMError) as e:
            self._fail(doc_id, str(e))
        except Exception as e:
            log.exception("document %s failed", doc_id)
            self._fail(doc_id, f"Unexpected error ({type(e).__name__}). See the server log.")
        finally:
            self._touch()

    def status(self) -> dict[str, Any]:
        c = self.cfg
        return {
            "state": self.state, "error": self.state_error, "resolver": c.resolver, "coref_model": c.coref_model,
            "embed_model": c.embed_model, "rerank_model": c.rerank_model if c.rerank_top else None,
            "llm": c.llm_model if self.llm else None, "chunks": len(self.index) if self.index else 0,
            "max_upload_mb": c.max_upload_mb,
        }  # fmt: skip
