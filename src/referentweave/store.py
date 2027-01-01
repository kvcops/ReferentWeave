"""SQLite is the only source of truth.

Text, chunks, links, keyword index and vectors commit in one transaction, so a
crash can never leave them out of step. The in-memory vector index is rebuilt
from here at start-up.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from .types import Block, Chunk, Link, Parsed

SCHEMA_VERSION = 2
ACTIVE = ("queued", "parsing", "resolving", "indexing")
# Legal moves of a document. Anything else is a bug or a lost race.
TRANSITIONS: dict[str, tuple[str, ...]] = {
    "queued": ("parsing", "resolving", "cancelled", "failed"),
    "parsing": ("resolving", "failed", "cancelled", "queued"),
    "resolving": ("indexing", "failed", "cancelled", "queued"),
    "indexing": ("ready", "failed", "cancelled", "queued"),
    "ready": ("queued",),
    "failed": ("queued",),
    "cancelled": ("queued",),
}

_SCHEMA = """
CREATE TABLE documents(
  id TEXT PRIMARY KEY, name TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE, size INTEGER NOT NULL,
  status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0, error TEXT, title TEXT NOT NULL DEFAULT '',
  pages INTEGER, chars INTEGER, chunks INTEGER NOT NULL DEFAULT 0, links INTEGER NOT NULL DEFAULT 0,
  text TEXT, blocks TEXT, warnings TEXT NOT NULL DEFAULT '[]', timings TEXT NOT NULL DEFAULT '{}',
  fingerprint TEXT, source BLOB, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE INDEX documents_status ON documents(status, created_at);
CREATE TABLE chunks(
  id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ord INTEGER NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL, page INTEGER, kind TEXT NOT NULL,
  crumbs TEXT NOT NULL, notes TEXT NOT NULL, vector BLOB NOT NULL, UNIQUE(doc_id, ord));
CREATE TABLE links(
  chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE, kind TEXT NOT NULL,
  ref_start INTEGER NOT NULL, ref_end INTEGER NOT NULL, ant_start INTEGER NOT NULL, ant_end INTEGER NOT NULL,
  confidence REAL NOT NULL);
CREATE INDEX links_chunk ON links(chunk_id);
CREATE VIRTUAL TABLE fts USING fts5(body, woven, crumbs, tokenize='porter unicode61 remove_diacritics 2');
"""

_QUERY_STOP = frozenset(
    "a an the of in on at to for from by with and or is are was were be been being do does did has have had "
    "what which who whom whose when where why how that this these those it its as into about can could would "
    "should will shall may might i you we they he she me my your our their his her them there s t".split()
)


class Conflict(Exception):
    """A document is not in a state that allows the request."""


# BM25 weight of source text, woven names, and title + headings. Tuned on NQ only.
BM25_WEIGHTS = (1.0, 0.3, 0.5)


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write = threading.RLock()
        self._all: list[sqlite3.Connection] = []
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            self._db.executescript(f"BEGIN;{_SCHEMA}PRAGMA user_version={SCHEMA_VERSION};COMMIT;")
        elif version != SCHEMA_VERSION:
            raise RuntimeError(f"{path} uses schema v{version}, this build needs v{SCHEMA_VERSION}")

    @property
    def _db(self) -> sqlite3.Connection:
        db = getattr(self._local, "db", None)
        if db is None:
            # check_same_thread=False only so close() can reach every connection.
            db = sqlite3.connect(self.path, isolation_level=None, timeout=30, check_same_thread=False)
            db.row_factory = sqlite3.Row
            for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "foreign_keys=ON", "cache_size=-32000"):
                db.execute(f"PRAGMA {pragma}")
            self._local.db = db
            with self._write:
                self._all.append(db)
        return db

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._write:
            db = self._db
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    def close(self) -> None:
        with self._write:
            for db in self._all:
                db.close()
            self._all.clear()
            self._local = threading.local()

    # -------------------------------------------------------------- documents

    def create(self, name: str, sha256: str, source: bytes) -> tuple[str, bool]:
        """Queue a new document. Same bytes twice returns the first one."""
        now = time.time()
        with self._tx() as db:
            row = db.execute("SELECT id, status FROM documents WHERE sha256=?", (sha256,)).fetchone()
            if row:
                if row["status"] in ("failed", "cancelled"):
                    db.execute(
                        "UPDATE documents SET status='queued', progress=0, error=NULL, source=?, name=?, updated_at=? "
                        "WHERE id=?",
                        (source, name, now, row["id"]),
                    )
                    return row["id"], True
                return row["id"], False
            doc_id = uuid.uuid4().hex[:12]
            db.execute(
                "INSERT INTO documents(id,name,sha256,size,status,source,created_at,updated_at) "
                "VALUES(?,?,?,?,'queued',?,?,?)",
                (doc_id, name, sha256, len(source), source, now, now),
            )
        return doc_id, True

    def move(self, doc_id: str, to: str, error: str | None = None) -> bool:
        """Change state if the move is legal. False means the document is gone or moved on.

        A finished document that is being indexed again keeps its old index until the
        new one is published. If that run is cancelled or fails, it is ready as before.
        """
        sources = [s for s, targets in TRANSITIONS.items() if to in targets]
        with self._tx() as db:
            cur = db.execute(
                "UPDATE documents SET "
                "status=CASE WHEN ? IN ('failed','cancelled') AND chunks>0 THEN 'ready' ELSE ? END, "
                "error=?, updated_at=?, progress=CASE WHEN ?='queued' THEN 0 ELSE progress END "
                f"WHERE id=? AND status IN ({','.join('?' * len(sources))})",
                (to, to, error, time.time(), to, doc_id, *sources),
            )
            return cur.rowcount == 1

    def progress(self, doc_id: str, value: float) -> None:
        with self._tx() as db:
            db.execute("UPDATE documents SET progress=? WHERE id=?", (min(max(value, 0.0), 1.0), doc_id))

    def save_parsed(self, doc_id: str, parsed: Parsed) -> None:
        blocks = json.dumps([[b.kind, b.start, b.end, b.level, b.page] for b in parsed.blocks])
        with self._tx() as db:
            db.execute(
                "UPDATE documents SET text=?, chars=?, blocks=?, title=?, pages=?, warnings=? WHERE id=?",
                (
                    parsed.text,
                    len(parsed.text),
                    blocks,
                    parsed.title,
                    parsed.pages,
                    json.dumps(parsed.warnings),
                    doc_id,
                ),
            )

    def load_parsed(self, doc_id: str) -> Parsed | None:
        r = self._db.execute(
            "SELECT text, blocks, title, pages, warnings FROM documents WHERE id=?", (doc_id,)
        ).fetchone()
        if r is None or r["text"] is None:
            return None
        return Parsed(
            r["text"], [Block(*b) for b in json.loads(r["blocks"])], r["title"], r["pages"], json.loads(r["warnings"])
        )

    def source(self, doc_id: str) -> tuple[str, bytes] | None:
        r = self._db.execute("SELECT name, source FROM documents WHERE id=?", (doc_id,)).fetchone()
        return (r["name"], r["source"]) if r and r["source"] is not None else None

    def publish(
        self,
        doc_id: str,
        text: str,
        chunks: Sequence[Chunk],
        crumbs: Sequence[str],
        notes: Sequence[str],
        terms: Sequence[str],
        vectors: np.ndarray,
        fingerprint: str,
        timings: dict[str, float],
    ) -> tuple[list[int], list[int]]:
        """Swap in a finished index for one document. Returns (new ids, replaced ids)."""
        if not np.isfinite(vectors).all():  # stored once, these would break every later start
            raise ValueError("the embedding model returned invalid numbers")
        with self._tx() as db:
            row = db.execute("SELECT status FROM documents WHERE id=?", (doc_id,)).fetchone()
            if row is None or row["status"] != "indexing":
                raise Conflict("document was deleted or cancelled while indexing")
            old = self._drop_chunks(db, doc_id)
            new = []
            for i, c in enumerate(chunks):
                cid = db.execute(
                    "INSERT INTO chunks(doc_id,ord,start,end,page,kind,crumbs,notes,vector) VALUES(?,?,?,?,?,?,?,?,?)",
                    (doc_id, i, c.start, c.end, c.page, c.kind, crumbs[i], notes[i],
                     np.asarray(vectors[i], "<f2").tobytes()),
                ).lastrowid  # fmt: skip
                assert cid is not None
                new.append(cid)
                db.execute(
                    "INSERT INTO fts(rowid,body,woven,crumbs) VALUES(?,?,?,?)",
                    (cid, text[c.start : c.end], terms[i], crumbs[i]),
                )
                db.executemany(
                    "INSERT INTO links VALUES(?,?,?,?,?,?,?)",
                    [(cid, x.kind, x.ref_start, x.ref_end, x.ant_start, x.ant_end, x.confidence) for x in c.links],
                )
            db.execute(
                "UPDATE documents SET status='ready', progress=1, error=NULL, source=NULL, fingerprint=?, timings=?, "
                "updated_at=?, chunks=?, links=? WHERE id=?",
                (fingerprint, json.dumps(timings), time.time(), len(new), sum(len(c.links) for c in chunks), doc_id),
            )
        return new, old

    @staticmethod
    def _drop_chunks(db: sqlite3.Connection, doc_id: str) -> list[int]:
        ids = [r[0] for r in db.execute("SELECT id FROM chunks WHERE doc_id=?", (doc_id,))]
        db.executemany("DELETE FROM fts WHERE rowid=?", [(i,) for i in ids])
        db.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        db.execute("UPDATE documents SET chunks=0, links=0 WHERE id=?", (doc_id,))
        return ids

    def delete(self, doc_id: str) -> list[int] | None:
        with self._tx() as db:
            if not db.execute("SELECT 1 FROM documents WHERE id=?", (doc_id,)).fetchone():
                return None
            ids = self._drop_chunks(db, doc_id)
            db.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        return ids

    def recover(self, fingerprint: str) -> list[str]:
        """After a restart: re-queue interrupted work and documents built with other settings."""
        with self._tx() as db:
            db.execute(
                "UPDATE documents SET status='queued', progress=0 WHERE status IN ('parsing','resolving','indexing')"
            )
            db.execute(
                "UPDATE documents SET status='queued', progress=0 WHERE status='ready' AND fingerprint IS NOT ?",
                (fingerprint,),
            )
            # Vectors from another model would poison the search until they are rebuilt.
            stale = db.execute(
                "SELECT id FROM documents WHERE chunks>0 AND fingerprint IS NOT ?",
                (fingerprint,),
            ).fetchall()
            for r in stale:
                self._drop_chunks(db, r["id"])
        return self.waiting()

    def waiting(self) -> list[str]:
        q = "SELECT id FROM documents WHERE status='queued' ORDER BY created_at"
        return [r[0] for r in self._db.execute(q)]

    _DOC = "id,name,size,status,progress,error,title,pages,warnings,timings,created_at,updated_at,chars,chunks,links"

    @staticmethod
    def _doc(r: sqlite3.Row) -> dict[str, Any]:
        return {**dict(r), "warnings": json.loads(r["warnings"]), "timings": json.loads(r["timings"])}

    def documents(self) -> list[dict[str, Any]]:
        return [self._doc(r) for r in self._db.execute(f"SELECT {self._DOC} FROM documents ORDER BY created_at DESC")]

    def document(self, doc_id: str) -> dict[str, Any] | None:
        r = self._db.execute(f"SELECT {self._DOC} FROM documents WHERE id=?", (doc_id,)).fetchone()
        return self._doc(r) if r else None

    def text(self, doc_id: str) -> str | None:
        r = self._db.execute("SELECT text FROM documents WHERE id=?", (doc_id,)).fetchone()
        return r["text"] if r else None

    def queued(self) -> int:
        return self._db.execute(
            f"SELECT count(*) FROM documents WHERE status IN ({','.join('?' * len(ACTIVE))})", ACTIVE
        ).fetchone()[0]

    # ------------------------------------------------------------- retrieval

    def vectors(self, dim: int) -> tuple[list[int], np.ndarray]:
        rows = self._db.execute("SELECT id, vector FROM chunks ORDER BY id").fetchall()
        good = [r for r in rows if len(r["vector"]) == 2 * dim]
        if not good:
            return [], np.empty((0, dim), np.float32)
        m = np.frombuffer(b"".join(r["vector"] for r in good), "<f2").reshape(-1, dim).astype(np.float32)
        fine = np.isfinite(m).all(axis=1)
        return [r["id"] for r, ok in zip(good, fine, strict=True) if ok], m[fine]

    def chunk_ids(self, doc_ids: Sequence[str]) -> np.ndarray:
        q = "SELECT id FROM chunks WHERE doc_id IN (SELECT value FROM json_each(?)) ORDER BY id"
        return np.array([r[0] for r in self._db.execute(q, (json.dumps(list(doc_ids)),))], np.int64)

    def keyword(
        self,
        query: str,
        k: int,
        doc_ids: Sequence[str] | None = None,
        weights: tuple[float, float, float] = BM25_WEIGHTS,
    ) -> list[tuple[int, float]]:
        match = fts_query(query)
        if not match:
            return []
        sql = f"SELECT fts.rowid, bm25(fts,{weights[0]:f},{weights[1]:f},{weights[2]:f}) AS s FROM fts "
        args: list[Any] = [match]
        where = "WHERE fts MATCH ?"
        if doc_ids is not None:
            sql += "JOIN chunks c ON c.id=fts.rowid "
            where += " AND c.doc_id IN (SELECT value FROM json_each(?))"
            args.append(json.dumps(list(doc_ids)))
        rows = self._db.execute(f"{sql}{where} ORDER BY s, fts.rowid LIMIT ?", (*args, k))
        return [(r[0], -r[1]) for r in rows]

    def chunks(self, ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        """Chunks with source text and links. Ids deleted meanwhile are simply absent."""
        key = json.dumps([int(i) for i in ids])
        pick = "(SELECT value FROM json_each(?))"
        db = self._db
        db.execute("BEGIN")  # one snapshot, so offsets and text always belong together
        try:
            rows = db.execute(
                "SELECT c.id,c.doc_id,c.ord,c.start,c.end,c.page,c.kind,c.crumbs,c.notes,d.name AS doc_name "
                f"FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE c.id IN {pick}",
                (key,),
            ).fetchall()
            links = db.execute(f"SELECT * FROM links WHERE chunk_id IN {pick} ORDER BY rowid", (key,)).fetchall()
            # Slicing in Python reads each document once; substr() would rescan it per chunk.
            texts = {i: self.text(i) or "" for i in {r["doc_id"] for r in rows}}
        finally:
            db.execute("COMMIT")
        out: dict[int, dict[str, Any]] = {}
        for r in rows:
            out[r["id"]] = {**dict(r), "text": texts[r["doc_id"]][r["start"] : r["end"]], "links": []}
        for r in links:
            chunk = out.get(r["chunk_id"])
            if chunk is not None:
                text, link = texts[chunk["doc_id"]], dict(r)
                del link["chunk_id"]
                link["ref"] = text[r["ref_start"] : r["ref_end"]]
                link["ant"] = text[r["ant_start"] : r["ant_end"]]
                chunk["links"].append(link)
        return out

    def doc_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        ids = [r[0] for r in self._db.execute("SELECT id FROM chunks WHERE doc_id=? ORDER BY ord", (doc_id,))]
        found = self.chunks(ids)
        return [found[i] for i in ids if i in found]


def query_words(query: str) -> list[str]:
    """Distinct lower-case words that carry meaning, or all words if none do."""
    toks = list(dict.fromkeys(t.lower() for t in re.findall(r"\w+", query) if any(c.isalnum() for c in t)))
    return ([t for t in toks if t not in _QUERY_STOP] or toks)[:64]


def fts_query(query: str) -> str:
    """Safe FTS5 query: quoted words joined by OR. User syntax has no effect."""
    return " OR ".join(f'"{t}"' for t in query_words(query))


__all__ = ["ACTIVE", "Conflict", "Link", "Store", "fts_query", "query_words"]
