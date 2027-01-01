"""Plain data passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

BlockKind = Literal["heading", "text", "list", "table", "code"]
LinkKind = Literal["coref", "alias", "table_header"]


@dataclass(slots=True, frozen=True)
class Block:
    """A structural unit of the canonical text."""

    kind: BlockKind
    start: int
    end: int
    level: int = 0  # heading depth
    page: int | None = None


@dataclass(slots=True)
class Parsed:
    text: str
    blocks: list[Block]
    title: str = ""
    pages: int | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class Mention:
    start: int
    end: int
    confidence: float = 1.0  # probability that this mention belongs to its cluster
    prev: tuple[int, int] | None = None  # the earlier mention it was linked to


@dataclass(slots=True, frozen=True)
class Link:
    """A reference in a chunk tied to the place in the document that explains it.

    Both sides are offsets into the source, so an entity can never be invented:
    its text is always ``text[ant_start:ant_end]``.
    """

    ref_start: int
    ref_end: int
    ant_start: int
    ant_end: int
    confidence: float
    kind: LinkKind = "coref"


@dataclass(slots=True)
class Chunk:
    start: int
    end: int
    headings: tuple[tuple[int, int], ...] = ()  # breadcrumb, as source offsets
    page: int | None = None
    kind: BlockKind = "text"
    links: list[Link] = field(default_factory=list)
