"""Low-level text utilities. Everything here works with character offsets.

Offsets are the backbone of the project: chunks, mentions and links are all
``[start, end)`` ranges into one immutable canonical string per document.
"""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
# Bullets from symbol fonts arrive as private characters.
_BULLETS = dict.fromkeys(map(ord, "\uf0b7\uf0a7\uf0d8\uf0fc\uf06e\uf071\uf0a8"), "\u2022")
_CONTROL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f]")
_SURROGATE = re.compile(r"[\ud800-\udfff]")

# Words the coreference model sees: clitics split off, numbers and dotted
# abbreviations kept whole, every other symbol on its own.
_WORD = re.compile(
    r"(?:[A-Za-z]\.){2,}"
    r"|(?:Mr|Mrs|Ms|Dr|Prof|Inc|Ltd|Co|Corp|Jr|Sr|St|vs|No)\.(?=\s)"
    r"|\d+(?:(?-i:[A-Z])[A-Za-z0-9]*|st|nd|rd|th|s)\b"  # 3M, 10K, 7th, 1990s
    r"|\d+(?:[.,]\d+)*"
    r"|[^\W\d_]+(?=n['\u2019]t\b)|n['\u2019]t\b"
    r"|['\u2019](?:s|re|ve|ll|d|m)\b"
    r"|[^\W_]+(?:_+[^\W_]+)*|[^\w\s]|_",  # "_Pequod_" is an italic name, snake_case is one word
    re.IGNORECASE,
)

_ABBREV = frozenset(
    "mr mrs ms dr prof inc ltd co corp jr sr st vs no fig figs eq eqs sec ch vol pp p ed eds al etc approx "
    "dept est gen gov hon lt col sgt capt rev sen rep e.g i.e cf ca u.s u.k u.n a.m p.m jan feb mar apr jun "
    "jul aug sep sept oct nov dec art para cl".split()
)
_SENT_END = re.compile(
    r"[.!?\u2026\u3002\uff01\uff1f]+[\"'\u201d\u2019)\]]*(?:\[\d+\])*(?=\s|$)|\n\s*\n|[\u3002\uff01\uff1f]"
)


def canonicalize(raw: str) -> str:
    """Make one stable string. Runs once, before any offset is taken."""
    s = _SURROGATE.sub("\ufffd", raw)
    s = unicodedata.normalize("NFC", s).translate(_ZERO_WIDTH).translate(_BULLETS)
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace("\x0b", "\n").replace("\x0c", "\n")
    s = s.replace("\u00a0", " ").replace("\u2028", "\n").replace("\u2029", "\n\n")
    s = _CONTROL.sub("", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip("\n")


def words(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Word spans inside ``text[start:end]``, as absolute offsets."""
    return [m.span() for m in _WORD.finditer(text, start, len(text) if end is None else end)]


def sentences(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Sentence spans that tile the non-blank part of ``text[start:end]``.

    Conservative: when unsure (abbreviation, initial, decimal, lowercase
    follow-up) it does not split. A missed split costs little; a wrong one cuts
    a fact in half.
    """
    end = len(text) if end is None else end
    out: list[tuple[int, int]] = []
    cur = start

    def push(a: int, b: int) -> None:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            out.append((a, b))

    for m in _SENT_END.finditer(text, start, end):
        if m.start() < cur:
            continue
        if m.group().startswith("."):
            left = text[max(cur, m.start() - 24) : m.start()]
            last = left.split()[-1].lstrip("([\"'\u201c").lower() if left.split() else ""
            after = text[m.end() : m.end() + 8].lstrip()
            if last in _ABBREV or (len(last) == 1 and last.isalpha()):
                continue
            if after and after[0].islower():
                continue
            if not last or (last.isdigit() and len(last) <= 3 and not text[cur : m.start()].strip(" \n0123456789")):
                continue  # list number such as "12."
        push(cur, m.end())
        cur = m.end()
    push(cur, end)
    return out
