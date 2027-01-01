"""Structure-aware chunking. A chunk is a range, never a rewritten string."""

from __future__ import annotations

from .text import sentences
from .types import Block, Chunk, Link


def _pieces(text: str, block: Block, limit: int) -> list[tuple[int, int]]:
    """Split one block into ranges no longer than ``limit`` where possible."""
    if block.end - block.start <= limit:
        return [(block.start, block.end)]
    if block.kind in ("table", "code", "list"):
        units, pos = [], block.start
        for line in text[block.start : block.end].splitlines(keepends=True):
            if line.strip():
                units.append((pos, pos + len(line.rstrip("\n"))))
            pos += len(line)
    else:
        units = sentences(text, block.start, block.end)
    out: list[tuple[int, int]] = []
    for a, b in units:
        while b - a > limit:  # one giant sentence or row: cut at whitespace
            cut = text.rfind(" ", a + limit // 2, a + limit)
            cut = a + limit if cut < 0 else cut
            out.append((a, cut))
            a = cut
            while a < b and text[a].isspace():
                a += 1
        if a < b:
            out.append((a, b))
    return out


def chunk(text: str, blocks: list[Block], max_chars: int = 1000, min_chars: int = 200) -> list[Chunk]:
    """Pack blocks into chunks.

    * sections never share a chunk, unless the first one is tiny;
    * tables and code stay apart from prose;
    * long tables split between rows, and each later part links back to the
      header row instead of copying it into the text.
    """
    chunks: list[Chunk] = []
    trail: list[tuple[int, Block]] = []
    cur: Chunk | None = None

    def flush() -> None:
        nonlocal cur
        if cur is not None and text[cur.start : cur.end].strip():
            chunks.append(cur)
        cur = None

    def crumbs() -> tuple[tuple[int, int], ...]:
        return tuple((b.start, b.end) for _, b in trail)

    for block in blocks:
        if block.kind == "heading":
            # Keep a heading with a short open section only if it is nested under it.
            if cur is not None and (cur.end - cur.start >= min_chars or block.level <= (trail[-1][0] if trail else 0)):
                flush()
            while trail and trail[-1][0] >= block.level:
                trail.pop()
            trail.append((block.level, block))

        solid = block.kind in ("table", "code")
        header: tuple[int, int] | None = None
        if block.kind == "table":
            nl = text.find("\n", block.start, block.end)
            if nl > 0:
                header = (block.start, nl)

        for i, (a, b) in enumerate(_pieces(text, block, max_chars)):
            new_kind = cur is not None and solid != (cur.kind in ("table", "code"))
            # A heading or short caption may lead into a table.
            if new_kind and solid and cur is not None and cur.end - cur.start < min_chars:
                new_kind = False
            if cur is not None and (new_kind or b - cur.start > max_chars):
                flush()
            if cur is None:
                cur = Chunk(a, b, crumbs(), block.page, block.kind)
                if header and i:
                    cur.links.append(Link(a, min(b, a + 1), header[0], header[1], 1.0, "table_header"))
            else:
                cur.end = b
                if solid:
                    cur.kind = block.kind
                elif cur.kind == "heading":
                    cur.kind = block.kind
                    cur.headings = crumbs()
    flush()

    # A heading with nothing under it is useless alone: give it to its neighbour.
    merged: list[Chunk] = []
    for c in chunks:
        prev = merged[-1] if merged else None
        if prev is not None and prev.kind == "heading" and c.end - prev.start <= max_chars * 1.25:
            c.start = prev.start
            merged[-1] = c
        else:
            merged.append(c)
    return merged
