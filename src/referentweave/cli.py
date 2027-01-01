"""Command line: ``referentweave serve`` and ``referentweave ask``."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="referentweave", description="Reference-aware document search")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="start the web app and API")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    a = sub.add_parser("ask", help="index files and ask one question in the terminal")
    a.add_argument("question")
    a.add_argument("files", nargs="*", type=Path)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from .config import get_settings

    cfg = get_settings()
    if args.cmd == "serve":
        import uvicorn

        from .api import create_app

        host = args.host or cfg.host
        if host not in ("127.0.0.1", "localhost", "::1") and not cfg.api_token:
            print("Warning: open to the network without RW_API_TOKEN.", file=sys.stderr)
        # Open event streams would otherwise hold shutdown forever.
        uvicorn.run(create_app(cfg), host=host, port=args.port or cfg.port, timeout_graceful_shutdown=5)
        return 0
    return _ask(cfg, args.question, args.files)


def _ask(cfg, question: str, files: list[Path]) -> int:
    from .answer import build_sources, extract
    from .engine import Engine

    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        print(f"File not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    logging.getLogger().setLevel(logging.WARNING)
    engine = Engine(cfg)
    engine.start()
    try:
        ids = [engine.submit(f.name, f.read_bytes())[0] for f in files]
        while not engine.wait_ready(0.2):
            if engine.state == "error":
                print(engine.state_error, file=sys.stderr)
                return 1
        for doc_id in ids:
            while (doc := engine.store.document(doc_id)) and doc["status"] not in ("ready", "failed", "cancelled"):
                time.sleep(0.1)
            if doc and doc["status"] != "ready":
                print(f"{doc['name']}: {doc['error'] or doc['status']}", file=sys.stderr)
        result = engine.search(question, cfg.top_k, ids or None)
        sources = build_sources(engine.store, result)
        # Fusion scores have another scale. min_score only fits reranker scores.
        judge = engine.reranker if result.counts.get("reranked") else None
        for w in result.warnings:
            print(w, file=sys.stderr)
        print(extract(question, sources, judge, cfg.min_score)["answer"])
        for x in sources:
            page = f", page {x['page']}" if x["page"] else ""
            print(f"\n[{x['n']}] {x['doc_name']}{page}  score {x['score']}")
            if x["notes"]:
                print(f"    {x['notes']}")
        return 0
    finally:
        engine.stop()


if __name__ == "__main__":
    raise SystemExit(main())
