"""Turn coreference clusters into per-chunk context notes.

This is the heart of ReferentWeave. For every chunk we ask: *which references
in here cannot be understood from this chunk alone?* Those, and only those,
get a note such as ``It = Project Odyssey``. Notes live in a separate lane next
to the chunk. The chunk text itself is never touched.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Sequence

from .text import words
from .types import Chunk, Link, Mention

PRONOUNS = frozenset(
    "it its itself they them their theirs themselves he him his himself she her hers herself this that these "
    "those one ones both such here there former latter".split()
)
# Speaker words and relative pronouns carry no resolvable document entity.
SKIP = frozenset(
    "i me my mine myself we us our ours ourselves you your yours yourself yourselves who whom whose which "
    "what where when why how that".split()
)
DETERMINERS = frozenset(
    "the a an this that these those its their his her our your my said such each every any some no both all "
    "another other".split()
)
_STOP = DETERMINERS | frozenset("of and or in on for to by with at from as is are was were 's ’s".split())
_CLAUSE = re.compile(
    r"[,;:\n(\[]|\s[\u2013\u2014-]\s|\b(?:that|which|who|whom|whose|where|when|while|because|was|were|is|are|has|have|had)\b"
)

# A name ends where a modifier begins: "the Black Death in medieval Europe".
_TAIL = re.compile(r"(?<=\w\w)\.\s|\s(?:in|during|following|after|before|from|under|between|into|by|with|as|to|on)\s")
_FIRM_DOT = re.compile(r"\b(?:Inc|Ltd|Corp|Co|Jr|Sr|[A-Z])\.$")

_ACRONYM = re.compile(r"\(\s*(?:the\s+)?[\"\u201c']?([A-Z][A-Za-z0-9&/-]{1,11})[\"\u201d']?\s*\)")
_DEFINED = re.compile(
    r"\((?:(?:hereinafter|hereafter|collectively|together|each|referred to as|the|an?|or|,)\s+)*"
    r"[\"\u201c]([^\"\u201c\u201d\n]{2,40})[\"\u201d]\s*\)",
    re.IGNORECASE,
)


def _strip(text: str, a: int, b: int) -> tuple[int, int]:
    """Drop possessive endings and edge punctuation from a span."""
    while b > a and (text[b - 1].isspace() or text[b - 1] in '.,;:"\u201d'):
        if text[b - 1] == "." and _FIRM_DOT.search(text[a:b]):
            break
        b -= 1
    if text[max(a, b - 2) : b].lower() in ("'s", "\u2019s"):
        b -= 2
    while a < b and (text[a].isspace() or text[a] in '"\u201c'):
        a += 1
    return a, b


def _content(text: str, a: int, b: int) -> frozenset[str]:
    out = set()
    for x, y in words(text, a, b):
        w = text[x:y].lower()
        if w not in _STOP and w[0].isalnum():
            out.add(w)
    return frozenset(out)


class _Namer:
    """Decides what a mention is: pronoun, proper name or plain noun phrase."""

    def __init__(self, text: str) -> None:
        self.text = text
        # "Growth slowed" is no name, "the Transformer" is: compare how often a word
        # is written small with how often it is capitalised in mid-sentence.
        self.small = Counter(re.findall(r"\b[a-z][a-z0-9]+\b", text))
        self.big = Counter(w.lower() for w in re.findall(r"(?<=[a-z0-9,] )[A-Z]\w+", text))

    def _firm(self, word: str) -> bool:
        low = word.lower()
        return sum(map(str.isupper, word)) > 1 or self.small[low] == 0 or self.big[low] > self.small[low]

    def kind(self, a: int, b: int) -> str:
        t = self.text
        toks = [t[x:y] for x, y in words(t, a, b)]
        low = [w.lower() for w in toks]
        if not toks or (len(toks) == 1 and low[0] in SKIP) or low[0] in ("i", "we", "you", "my", "our", "your"):
            return "skip"
        if len(toks) == 1 and low[0] in PRONOUNS:
            return "pronoun"
        body = [w for w in toks if w.lower() not in _STOP]
        if not body:
            return "pronoun" if low[0] in PRONOUNS else "skip"
        names = [w for w in body if any(c.isupper() for c in w)]
        if any(map(self._firm, names)) or len(names) >= 2:
            return "name"
        if all(not w[0].isalpha() for w in body):
            return "skip"  # bare numbers, dates, symbols
        return "noun"


def _core(text: str, a: int, b: int) -> tuple[int, int]:
    """Shorten a long mention to its head: cut before the first clause marker."""
    a, b = _strip(text, a, b)
    if b - a > 40:
        m = _CLAUSE.search(text, a + 3, b)
        if m and m.start() - a >= 3:
            a, b = _strip(text, a, m.start())
    return a, b


def _representative(
    text: str, cluster: Sequence[Mention], namer: _Namer, min_conf: float
) -> tuple[int, int, float, str] | None:
    """Most informative trustworthy mention: names first, then full noun phrases."""
    names, nouns = [], []
    for m in cluster:
        if m.confidence < min_conf:
            continue
        kind = namer.kind(m.start, m.end)
        if kind not in ("name", "noun"):
            continue
        a, b = _core(text, m.start, m.end)
        if b <= a or b - a > 120:
            continue
        kind = namer.kind(a, b)
        if kind == "name":
            tail = next((t for t in _TAIL.finditer(text, a, b) if _capitals(text, a, t.start())), None)
            if tail:
                a, b = _strip(text, a, tail.start())
            caps = _capitals(text, a, b)
            plain = len(_content(text, a, b)) - caps
            if caps:
                names.append((a, b, m.confidence, min(caps, 6) - 0.5 * plain))
        elif size := len(_content(text, a, b)):
            nouns.append((a, b, m.confidence, size))
    if names:
        # How often each name's words recur guards against one odd long mention.
        # Sorted, because set order changes from run to run and would change ties.
        freq = Counter(w for a, b, _, _ in sorted(names) for w in sorted(_content(text, a, b)))
        top = freq.most_common(1)[0][0]
        pool = [n for n in names if top in _content(text, n[0], n[1])]
        a, b, c, _ = max(pool, key=lambda n: (n[3], -n[0]))
        return a, b, c, "name"
    nouns = [n for n in nouns if n[3] >= 2]
    if nouns:
        # Without a name, the first full description is where the thing was introduced.
        a, b, c, _ = min(nouns)
        return a, b, c, "noun"
    return None


def _capitals(text: str, a: int, b: int) -> int:
    """Content words that carry a capital letter."""
    return sum(
        1 for x, y in words(text, a, b) if text[x:y].lower() not in _STOP and any(c.isupper() for c in text[x:y])
    )


def _informative(text: str, m: Mention, kind: str, rep: tuple[int, int], rep_words: frozenset[str]) -> bool:
    """A name needs a note only if the antecedent adds another *name* word."""
    if kind != "name":
        return True
    own = _content(text, m.start, m.end)
    return any(
        text[x:y].lower() in rep_words - own and any(c.isupper() for c in text[x:y]) for x, y in words(text, *rep)
    )


def weave(
    text: str,
    chunks: list[Chunk],
    clusters: Sequence[Sequence[Mention]],
    min_confidence: float = 0.7,
    max_links: int = 8,
) -> list[Chunk]:
    """Attach links to ``chunks`` in place and return them."""
    namer = _Namer(text)
    starts = [c.start for c in chunks]

    def home(pos: int) -> int | None:
        i = bisect_left(starts, pos + 1) - 1
        return i if i >= 0 and pos < chunks[i].end else None

    found: dict[int, list[Link]] = {}
    pronoun_of: dict[tuple[int, int], tuple[int, int, float]] = {}
    for cluster in clusters:
        rep = _representative(text, cluster, namer, min_confidence)
        if rep is None:
            continue
        ra, rb, rc, rep_kind = rep
        rep_words = _content(text, ra, rb)
        per_chunk: dict[int, list[Mention]] = {}
        for m in cluster:
            i = home(m.start)
            if i is not None:
                per_chunk.setdefault(i, []).append(m)
        for i, members in per_chunk.items():
            # Self-contained: the chunk already spells the entity out.
            if any(rep_words <= _content(text, m.start, m.end) for m in members):
                continue
            usable = []
            for m in members:
                kind = namer.kind(m.start, m.end)
                if rep_kind == "noun" and ra >= m.start:
                    continue  # a later description does not explain an earlier phrase
                if (
                    m.confidence >= min_confidence
                    and kind != "skip"
                    and _informative(text, m, kind, (ra, rb), rep_words)
                ):
                    usable.append((kind != "pronoun", m))
            if not usable:
                continue
            _, m = min(usable, key=lambda u: (u[0], u[1].start))  # earliest pronoun, else earliest phrase
            found.setdefault(i, []).append(Link(m.start, m.end, ra, rb, min(m.confidence, rc)))
        for m in cluster:
            if m.confidence >= min_confidence and namer.kind(m.start, m.end) == "pronoun":
                pronoun_of[(m.start, m.end)] = (ra, rb, min(m.confidence, rc))

    for link in _aliases(text):
        short = text[link.ref_start : link.ref_end]
        full = _content(text, link.ant_start, link.ant_end)
        for m in re.finditer(rf"(?<!\w){re.escape(short)}(?!\w)", text):
            i = home(m.start())
            if m.start() <= link.ref_start or i is None:
                continue
            c = chunks[i]
            if any(x.kind == "alias" and text[x.ref_start : x.ref_end] == short for x in found.get(i, [])):
                continue
            if full <= _content(text, c.start, c.end):
                continue
            found.setdefault(i, []).append(Link(m.start(), m.end(), link.ant_start, link.ant_end, 1.0, "alias"))

    for i, links in found.items():
        # An antecedent may hold a pronoun of its own ("their cloud platform").
        # Follow it, so the note names the real owner too.
        seen = {(x.ant_start, x.ant_end) for x in links}
        queue = list(links)
        for _ in range(2):
            fresh = []
            for x in queue:
                for (pa, pb), (qa, qb, qc) in _inside(pronoun_of, x.ant_start, x.ant_end):
                    if (qa, qb) not in seen and not (qa <= pa and pb <= qb):
                        seen.add((qa, qb))
                        fresh.append(Link(pa, pb, qa, qb, min(qc, x.confidence)))
            if not fresh:
                break
            links.extend(fresh)
            queue = fresh
        unique: dict[frozenset[str], Link] = {}
        for x in sorted(links, key=lambda x: x.kind != "alias"):  # author-written definitions win
            unique.setdefault(_content(text, x.ant_start, x.ant_end) - _content(text, x.ref_start, x.ref_end), x)
        order = sorted(unique.values(), key=lambda x: (x.ref_start < chunks[i].start, x.ref_start))
        chunks[i].links = chunks[i].links + order[:max_links]
    return chunks


def _inside(table: dict, a: int, b: int):
    if b - a > 200:
        return []
    return [(k, v) for k, v in ((k, table[k]) for k in _spans_within(table, a, b)) if v]


def _spans_within(table: dict, a: int, b: int):
    # Mentions inside a representative are at most a few words long.
    return [(x, y) for x in range(a, b) for y in range(x + 1, min(b, x + 11) + 1) if (x, y) in table]


def _aliases(text: str) -> list[Link]:
    """Definitions written by the author: ``Long Form (LF)`` and ``Acme Corp (the "Buyer")``."""
    out: dict[str, Link] = {}
    for m in _ACRONYM.finditer(text):
        short = m.group(1)
        letters = [c.lower() for c in short if c.isalnum()]
        if sum(c.isupper() for c in short) < 2:
            continue
        left = text[max(0, m.start() - 160) : m.start()]
        cut = max(left.rfind("\n"), left.rfind(". "), left.rfind(";"), left.rfind("("))
        base = max(0, m.start() - 160) + cut + 1
        toks = [t for t in words(text, base, m.start()) if text[t[0]].isalnum()]
        start = _match_initials(text, toks[-(len(letters) + 5) :], letters)
        if start is not None:
            a, b = _strip(text, start, m.start())
            out.setdefault(short, Link(m.start(1), m.end(1), a, b, 1.0, "alias"))
    for m in _DEFINED.finditer(text):
        name = m.group(1).strip()
        left_edge = max(0, m.start() - 120)
        left = text[left_edge : m.start()]
        # Walk back over the capitalised run directly before the parenthesis.
        run = re.search(
            r"((?:[A-Z][\w&.\u2019'-]*|\d+)(?:,?\s+(?:[A-Z][\w&.\u2019'-]*|of|and|the|&|\d+))*),?\s*$", left
        )
        if run and name[:1].isupper() and name.lower() not in run.group(1).lower():
            a, b = _strip(text, left_edge + run.start(1), left_edge + run.end(1))
            if b - a >= 3:
                out.setdefault(name, Link(m.start(1), m.start(1) + len(name), a, b, 1.0, "alias"))
    return list(out.values())


def _match_initials(text: str, toks: list[tuple[int, int]], letters: list[str]) -> int | None:
    """Schwartz-Hearst style check, strict on word starts."""
    for i in range(len(toks) - 1, -1, -1):
        if text[toks[i][0]].lower() != letters[0]:
            continue
        k = 0
        for a, b in toks[i:]:
            w = text[a:b].lower()
            if k < len(letters) and w[0] == letters[k]:
                k += 1
                # "Quantum ElectroDynamics" style: later letters may sit inside a word.
                while k < len(letters) and letters[k] in w[1:] and not _starts_later(text, toks, b, letters[k]):
                    k += 1
            elif w in _STOP:
                continue
            else:
                break
        if k == len(letters) and len(toks) - i >= 2:  # one word is not an expansion
            return toks[i][0]
    return None


def _starts_later(text: str, toks: list[tuple[int, int]], pos: int, letter: str) -> bool:
    return any(a >= pos and text[a].lower() == letter for a, _ in toks)


def notes(text: str, chunk: Chunk) -> str:
    """Readable cheat sheet: ``It = Project Odyssey; They = thruster valves``."""
    parts = []
    for x in chunk.links:
        ant = _squash(text[x.ant_start : x.ant_end])
        if x.kind == "table_header":
            parts.append(f"columns: {ant}")
        else:
            parts.append(f"{_squash(text[x.ref_start : x.ref_end])} = {ant}")
    return "; ".join(parts)


def terms(text: str, chunk: Chunk) -> str:
    """Only the resolved names, for the keyword index."""
    return "\n".join(_squash(text[x.ant_start : x.ant_end]) for x in chunk.links)


def breadcrumb(text: str, chunk: Chunk, title: str = "") -> str:
    own = text[chunk.start : chunk.end]
    parts = [_squash(text[a:b]).lstrip("# ").strip() for a, b in chunk.headings]
    parts = [p for p in parts if p and p not in own]
    if title and title not in parts[:1]:
        parts.insert(0, title)
    return " > ".join(parts)


def _squash(s: str) -> str:
    return " ".join(s.split())
