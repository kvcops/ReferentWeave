"""HTTP API and static UI."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from . import __version__
from .answer import NOT_FOUND, build_sources, check_citations, extract, generate
from .config import Settings, get_settings
from .engine import Busy, Engine, NotReady
from .llm import LLMError
from .store import Conflict

log = logging.getLogger(__name__)
WEB = Path(__file__).resolve().parents[2] / "web" / "dist"


class Ask(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    doc_ids: list[str] | None = Field(None, max_length=1000)
    top_k: int | None = Field(None, ge=1, le=20)
    rerank: bool = True
    use_llm: bool = True

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.encode("utf-8", "ignore").decode().replace("\x00", "").strip()
        if not v:
            raise ValueError("The question is empty.")
        return v


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _engine(request: Request) -> Engine:
    return request.app.state.engine


# Module level on purpose: postponed annotations cannot see names inside create_app.
E = Annotated[Engine, Depends(_engine)]

_STREAM = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def create_app(cfg: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    cfg = cfg or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.engine = engine or Engine(cfg)
        app.state.engine.start()
        app.state.closing = False
        yield
        app.state.closing = True
        await run_in_threadpool(app.state.engine.stop)

    def guard(authorization: Annotated[str | None, Header()] = None) -> None:
        if cfg.api_token:
            want = f"Bearer {cfg.api_token.get_secret_value()}"
            if not secrets.compare_digest((authorization or "").encode(), want.encode()):
                raise HTTPException(401, "Missing or wrong API token.", {"WWW-Authenticate": "Bearer"})

    app = FastAPI(title="ReferentWeave", version=__version__, lifespan=lifespan)
    if cfg.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=cfg.cors_origins, allow_methods=["*"], allow_headers=["*"])
    secured = [Depends(guard)]

    @app.exception_handler(KeyError)
    async def _missing(_: Request, __: KeyError) -> JSONResponse:
        return JSONResponse({"detail": "This document does not exist."}, 404)

    @app.exception_handler(Conflict)
    async def _conflict(_: Request, e: Conflict) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, 409)

    @app.exception_handler(NotReady)
    async def _not_ready(_: Request, e: NotReady) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, 503, {"Retry-After": "5"})

    @app.exception_handler(Busy)
    async def _busy(_: Request, e: Busy) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, 429, {"Retry-After": "10"})

    @app.get("/api/health")
    def health(e: E) -> dict[str, Any]:
        return {"version": __version__, "state": e.state, "auth": cfg.api_token is not None}

    @app.get("/api/status", dependencies=secured)
    def status(e: E) -> dict[str, Any]:
        return e.status()

    @app.get("/api/documents", dependencies=secured)
    def documents(e: E) -> list[dict[str, Any]]:
        return e.store.documents()

    @app.post("/api/documents", status_code=202, dependencies=secured)
    async def upload(file: UploadFile, e: E) -> dict[str, Any]:
        limit = cfg.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"The file is larger than {cfg.max_upload_mb} MB.")
        if not data:
            raise HTTPException(422, "The file is empty.")
        # The name is only a label. It never becomes a path.
        raw = (file.filename or "document").replace("\\", "/").encode("utf-8", "ignore").decode()
        name = "".join(c for c in PurePosixPath(raw).name if c.isprintable())[-200:] or "document"
        doc_id, created = await run_in_threadpool(e.submit, name, data)
        return {"id": doc_id, "created": created}

    @app.get("/api/documents/{doc_id}", dependencies=secured)
    def document(doc_id: str, e: E) -> dict[str, Any]:
        doc = e.store.document(doc_id)
        if doc is None:
            raise KeyError(doc_id)
        return {**doc, "text": e.store.text(doc_id), "passages": e.store.doc_chunks(doc_id)}

    @app.delete("/api/documents/{doc_id}", status_code=204, dependencies=secured)
    def delete(doc_id: str, e: E) -> None:
        e.delete(doc_id)

    @app.post("/api/documents/{doc_id}/retry", status_code=202, dependencies=secured)
    def retry(doc_id: str, e: E) -> dict[str, str]:
        e.retry(doc_id)
        return {"id": doc_id}

    @app.post("/api/documents/{doc_id}/cancel", status_code=202, dependencies=secured)
    def cancel(doc_id: str, e: E) -> dict[str, str]:
        e.cancel(doc_id)
        return {"id": doc_id}

    @app.get("/api/events", dependencies=secured)
    async def events(request: Request, e: E) -> StreamingResponse:
        """Library state, pushed whenever something changes."""

        async def feed() -> AsyncIterator[str]:
            seen, quiet = -1, 0.0
            while not request.app.state.closing and not await request.is_disconnected():
                if e.version != seen:
                    seen, quiet = e.version, 0.0
                    docs = await run_in_threadpool(e.store.documents)
                    yield _sse("library", {"status": e.status(), "documents": docs})
                elif quiet > 15:
                    quiet = 0.0
                    yield ": ping\n\n"
                await asyncio.sleep(0.3)
                quiet += 0.3

        return StreamingResponse(feed(), media_type="text/event-stream", headers=_STREAM)

    async def _find(e: Engine, ask: Ask) -> dict[str, Any]:
        res = await run_in_threadpool(e.search, ask.query, ask.top_k or cfg.top_k, ask.doc_ids, ask.rerank)
        sources = await run_in_threadpool(build_sources, e.store, res)
        return {"sources": sources, "timings": res.timings, "counts": res.counts, "warnings": res.warnings}

    @app.post("/api/search", dependencies=secured)
    async def search(ask: Ask, e: E) -> dict[str, Any]:
        return await _find(e, ask)

    @app.post("/api/ask", dependencies=secured)
    async def answer(ask: Ask, e: E) -> StreamingResponse:
        found = await _find(e, ask)  # errors here still get a normal HTTP status
        sources = found["sources"]
        judge = e.reranker if ask.rerank and found["counts"].get("reranked") else None

        async def feed() -> AsyncIterator[str]:
            yield _sse("sources", found)
            quoted = await run_in_threadpool(extract, ask.query, sources, judge, cfg.min_score)
            warnings: list[str] = []
            if not quoted["found"]:
                yield _sse("done", {"answer": NOT_FOUND, "mode": "none", "cited": [], "quotes": [], "warnings": []})
                return
            if ask.use_llm and e.llm:
                buf = ""
                try:
                    async for piece in generate(e.llm, ask.query, sources):
                        buf += piece
                        yield _sse("delta", piece)
                    if buf.strip():
                        text, cited, notes = check_citations(buf, len(sources))
                        yield _sse(
                            "done", {"answer": text, "mode": "llm", "cited": cited, "quotes": [], "warnings": notes}
                        )
                        return
                    warnings.append("The LLM sent an empty answer. Showing exact quotes instead.")
                except LLMError as err:
                    warnings.append(f"{err} Showing exact quotes instead.")
            cited = sorted({q["n"] for q in quoted["quotes"]})
            yield _sse("done", {"answer": quoted["answer"], "mode": "quotes", "cited": cited,
                                "quotes": quoted["quotes"], "warnings": warnings})  # fmt: skip

        async def safe() -> AsyncIterator[str]:
            try:
                async for x in feed():
                    yield x
            except Exception:
                log.exception("answer failed")
                yield _sse("error", {"detail": "The answer could not be finished. See the server log."})

        return StreamingResponse(safe(), media_type="text/event-stream", headers=_STREAM)

    if WEB.is_dir():
        app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
