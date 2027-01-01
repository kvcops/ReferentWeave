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
from dataclasses import dataclass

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
_VAGUE = frozenset(
    "someone somebody something anyone anybody anything everyone everybody everything nobody nothing none another "
    "others one".split()
)
_SUBJECTS = frozenset("he she it they him them himself herself itself themselves".split())
_MALE = frozenset(
    "he him his himself mr sir lord king prince duke man boy gentleman father son brother uncle husband grandfather "
    "nephew monsieur".split()
)
_FEMALE = frozenset(
    "she her hers herself mrs miss ms madam madame lady queen princess duchess woman girl mother daughter sister aunt "
    "wife grandmother niece mademoiselle".split()
)
_THING_PRONOUNS = frozenset("it its itself".split())
_TITLES = frozenset(
    "mr mrs ms miss dr prof professor sir lord lady madam madame aunt uncle captain colonel general king queen prince "
    "princess president saint st inc ltd corp corporation company llc co".split()
)
_OWNER = re.compile(r"(?:his|her|its|their)\b", re.IGNORECASE)
_STOP = DETERMINERS | frozenset("of and or in on for to by with at from as is are was were 's ’s".split())
_CLAUSE = re.compile(
    r"[,;:\n(\[]|\s[\u2013\u2014-]\s|\b(?:that|which|who|whom|whose|where|when|while|because|was|were|is|are|has|have|had)\b"
)

# Spans the model sometimes draws across a sentence end or a quotation.
_BROKEN = re.compile(r"^(?:ARTICLE|SECTION|Article|Section)\b|[;!?\"\u201c\u201d]|\w\w\w\.\s+[A-Z]|\n\s*\n")

# A name ends where a modifier begins: "the Black Death in medieval Europe".
_TAIL = re.compile(
    r"(?<=\w\w)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bProf)(?<!\bCapt)(?<!\bCol)(?<!\bGen)(?<!\bRev)(?<!\bSir)\.\s|\s(?:in|during|following|after|before|from|under|between|into|by|with|as|to|on)\s"
)
_FIRM_DOT = re.compile(r"\b(?:Inc|Ltd|Corp|Co|Jr|Sr|[A-Z])\.$")

_ACRONYM = re.compile(r"\(\s*(?:the\s+)?[\"\u201c']?([A-Z][A-Za-z0-9&/-]{1,11})[\"\u201d']?\s*\)")
_DEFINED = re.compile(
    r"\(\s*(?:(?:hereinafter|hereafter|collectively|together|individually|each|(?:referred|known) to as|known as|this|"
    r"the|an?|or|and|as|,)\s+)*[\"\u201c]([^\"\u201c\u201d\n]{2,40}?)[,.]?[\"\u201d]",
    re.IGNORECASE,
)
# Share of such links that were right in a hand check of real contracts.
DEFINED_CONFIDENCE = 0.9
_FIRMS = (
    r"Inc Incorporated LLC L\.L\.C Ltd Limited Corp Corporation Company Co\. LP L\.P LLP L\.L\.P PLC GmbH AG S\.?A "
    r"N\.?V B\.?V S\.?r\.?l S\.?p\.?A Pte Pty N\.A University Bank Trust Association Foundation Institute Partners "
    r"Partnership Holdings Group"
).split()
_FIRM = "(?:" + "|".join(dict.fromkeys([*_FIRMS, *(f.upper() for f in _FIRMS), "plc"])) + r")(?![\w])\.?"
_CAP = r"(?:[A-Z][\w&.\u2019'/-]*|\d+[A-Za-z][\w&-]*|&)"
# A company name: capitalised words that end in a legal form.
_ORG = re.compile(rf"{_CAP}(?:,?\s+(?:{_CAP}|of|the|for|de))*?,?\s+{_FIRM}(?:,?\s+{_FIRM})*")
_LEAD = re.compile(
    r"^.*\b(?:BETWEEN|AMONG|AND|WITH|BY|WHEREAS|THIS|Between|Among|And|With|By|Whereas|This|Report\s+of|REPORT\s+OF)\s+",
    re.DOTALL,
)
# What may stand between a party's name and its "(the Company)": a description, never a statement.
_ENTITY = (
    r"corporation|company|partnership|limited|trust|bank|association|subsidiary|division|organi[sz]ation|entity|"
    r"individual|university|institut\w+|firm|cooperative|society|body|person|affiliate|foundation"
)
_APPOSITION = re.compile(
    rf"^[\s,;]*(?:$|an?\s+(?:[\w.'\u2019-]+\s+){{0,8}}(?:{_ENTITY})\b|(?:with|having|whose|located|organi[sz]ed|incorporated|"
    r"existing|registered|acting|together with|on behalf of|by and through|and its|of|at)\b|\d)",
    re.IGNORECASE,
)
_VERB = re.compile(
    r"\b(?:shall|will|may|must|agrees?|desires?|wish(?:es)?|pays?|paid|grants?|granted|provides?)\b|[.;]\s+[A-Z]\w+\s"
)
_OWNED = re.compile(
    r"(?:subsidiary|division|affiliate|unit|part|member) of|owned by|successor|known as|[dfa]/[bk]/a", re.I
)
_GENERIC = frozenset("limited liability company corporation inc llc partnership general the of".split())
# A defined term that ends in one of these is an object, so no company name explains it.
_THINGS = frozenset(
    "agreement agreements contract securities shares stock notes bonds rules plan property ip rights products product "
    "services service fee fees price payment payments amount period term territory work software materials information "
    "data technology program project site subsidiaries affiliates marks trademarks patents license amendment documents "
    "account premises facility equipment system invention inventions results report orders order loan".split()
)
_DATE = re.compile(
    r"(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?)?(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+(?:\d{1,2}(?:st|nd|rd|th)?,?\s+)?\d{4}[\s,]*$"
)
_CALENDAR = frozenset(
    "january february march april may june july august september october november december monday tuesday wednesday "
    "thursday friday saturday sunday fiscal year years quarter three six nine month months ended".split()
)
_ORDINALS = frozenset(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "i ii iii iv vi vii viii ix".split()
)
_LEGAL_FORM = re.compile(
    r"(?:Inc|Corp|Corporation|Company|Co|Ltd|Limited|LLC|PLC|plc|INC|CORP|CORPORATION|COMPANY|LTD)\.?"
)
# "3M acquired Aearo" is a statement that starts with a name.
_STATEMENT = re.compile(r"(?<=\w)\s+(?:[a-z]{3,}ed|is|are|was|were|has|had|have|will|shall|may)\s+(?=\S)")
# "3M's Annual Report" holds the name 3M and is something else.
_POSSESSED = re.compile(r"\w['\u2019]s?\s+(?=\w)")
_NUMBER = re.compile(r"\d[\d.,]*(?:st|nd|rd|th|s)?")
_LEGAL_NAME = re.compile(rf"((?:{_CAP}\s+){{0,2}}{_CAP}),?\s+{_LEGAL_FORM.pattern}(?!\w)")
_RUN = re.compile(rf"(?<![\w]){_CAP}(?:,?\s+(?:{_CAP}|of|and|the|for))*[\s,]*$")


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
        w = text[x:y].lower().rstrip(".")  # "Mr." is "mr", "Inc." is "inc"
        if w and w not in _STOP and w[0].isalnum():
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

        # "3M Company" makes "3M" a company, so "3M Belgium" is another one.
        self.companies = {" ".join(m.group(1).split()).lower() for m in _LEGAL_NAME.finditer(text)}

    def unit(self, a: int, b: int) -> bool:
        """True for "3M Belgium": a company's name that goes on with something other than its legal form."""
        toks = [self.text[x:y] for x, y in words(self.text, a, b)]
        if toks and toks[0].lower() == "the":
            del toks[0]
        return any(
            " ".join(toks[:k]).lower() in self.companies
            and toks[k][0].isupper()
            and not _LEGAL_FORM.fullmatch(toks[k])
            and not re.fullmatch(_FIRM, toks[k])
            for k in range(1, min(4, len(toks)))
        )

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
        if low[0] in _SUBJECTS or low[0] in _VAGUE:
            return "skip"  # "she became a mere nothing" is a statement, not a thing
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
    if number := re.match(r"(?:[A-Z]|\d{1,3}(?:\.\d+)*)[.)]\s+(?=\S{2})", text[a:b]):
        a += number.end()  # "E. Acme Ltd" is item E of a list
    a, b = _strip(text, a, b)
    if b - a > 40:
        m = _CLAUSE.search(text, a + 3, b)
        if m and m.start() - a >= 3:
            a, b = _strip(text, a, m.start())
    return a, b


@dataclass(frozen=True, slots=True)
class _Entity:
    """One thing a cluster talks about, and where it is named."""

    start: int
    end: int
    confidence: float
    kind: str  # "name" or "noun"
    words: frozenset[str]
    at: tuple[int, ...]  # start of every mention that names it, ascending
    weight: int


def _entities(text: str, cluster: Sequence[Mention], namer: _Namer, min_conf: float) -> list[_Entity]:
    """The named things in a cluster, most frequent first. Usually one.

    A cluster should be one thing. When the model has glued two people together
    it holds names with no word in common. They stay apart here, so that a
    pronoun can take the name next to it and not the most popular one.
    """
    names, nouns = [], []
    for m in sorted(cluster, key=lambda m: (m.start, m.end)):
        if m.confidence < min_conf:
            continue
        kind = namer.kind(m.start, m.end)
        if kind not in ("name", "noun"):
            continue
        a, b = _core(text, m.start, m.end)
        if b <= a or b - a > 120 or _BROKEN.search(text, a, b):
            continue
        kind = namer.kind(a, b)
        if kind == "name":
            tail = next((t for t in _TAIL.finditer(text, a, b) if _capitals(text, a, t.start())), None)
            if tail:
                a, b = _strip(text, a, tail.start())
            verb = next((v for v in _STATEMENT.finditer(text, a, b) if _capitals(text, a, v.start())), None)
            if verb:
                a, b = _strip(text, a, verb.start())
            caps = _capitals(text, a, b)
            own = _content(text, a, b)
            if caps and own - _TITLES:
                names.append(
                    (
                        a,
                        b,
                        m.confidence,
                        min(caps, 6) - 0.5 * (len(own) - caps),
                        own - _TITLES,
                        (namer.unit(a, b), bool(_POSSESSED.search(text, a, b))),
                    )
                )
        elif size := len(_content(text, a, b)):
            nouns.append((a, b, m.confidence, size))
    if names:
        groups: list[list] = []
        for n in names:
            near = [g for g in groups if any(n[5] == o[5] and (n[4] & o[4] or _initials(text, n, o)) for o in g)]
            for g in near[1:]:
                near[0].extend(g)
                groups.remove(g)
            near[0].append(n) if near else groups.append([n])
        out = []
        for g in groups:
            # Counting words guards against one odd long mention.
            freq = Counter(w for n in sorted(g, key=lambda n: n[:2]) for w in sorted(n[4]))
            top = freq.most_common(1)[0][0]
            a, b, c, *_ = max((n for n in g if top in n[4]), key=lambda n: (n[3], -n[0]))
            out.append(_Entity(a, b, c, "name", _content(text, a, b), tuple(sorted(n[0] for n in g)), len(g)))
        return sorted(out, key=lambda e: (-e.weight, e.at[0]))
    nouns = [n for n in nouns if n[3] >= 2]
    # "his old house" explains little while "the house by the river" is at hand.
    nouns = [n for n in nouns if not _OWNER.match(text, n[0])] or nouns
    if nouns:
        # Without a name, the first full description is where the thing was introduced.
        a, b, c, _ = min(nouns)
        return [_Entity(a, b, c, "noun", _content(text, a, b), (a,), 1)]
    return []


def _initials(text: str, n: tuple, o: tuple) -> bool:
    """IBM and International Business Machines are one name."""
    for x, y in ((n, o), (o, n)):
        short = text[x[0] : x[1]].replace(".", "")
        if short.isupper() and short.isalpha() and len(short) > 1:
            heads = "".join(text[a] for a, b in words(text, y[0], y[1]) if text[a].isupper())
            if heads == short:
                return True
    return False


def _gender(words_: frozenset[str] | set[str]) -> str:
    """ "m", "f", or "" when the words do not say."""
    m, f = bool(words_ & _MALE), bool(words_ & _FEMALE)
    return "m" if m and not f else "f" if f and not m else ""


def _clash(text: str, m: Mention, e: _Entity) -> bool:
    """A "she" is no "Mr. Darcy", and an "it" is no "Mrs. Bennet"."""
    ref = text[m.start : m.end].lower()
    if ref in _THING_PRONOUNS:
        return bool(e.words & (_MALE | _FEMALE) - {"king", "queen", "father", "mother"})
    own = _content(text, m.start, m.end)
    for marks in (_ORDINALS, {w for w in own | e.words if _NUMBER.fullmatch(w)}):
        if own & marks and e.words & marks and not own & e.words & marks:
            return True  # the Seventh Circuit is not the Eighth, Phase 1 is not Phase 2
    want, got = _gender({w.lower() for w in re.findall(r"\w+", ref)}), _gender(e.words)
    return bool(want and got and want != got)


def _is_date(text: str, m: Mention) -> bool:
    return all(w in _CALENDAR or _NUMBER.fullmatch(w) for w in _content(text, m.start, m.end))


def _owner_of(text: str, m: Mention, e: _Entity) -> bool:
    """ "3M" next to "3M's Annual Report"."""
    cut = _POSSESSED.search(text, e.start, e.end)
    return bool(cut and _content(text, m.start, m.end) <= _content(text, e.start, cut.start() + 1))


def _two_people(text: str, m: Mention, e: _Entity) -> bool:
    """ "Mr. Weston" and "Mr. Woodhouse": both carry a title, no name in common."""
    own = _content(text, m.start, m.end)
    return bool(own & _TITLES and e.words & _TITLES and not (own - _TITLES) & e.words)


def _pick(text: str, m: Mention, kind: str, entities: list[_Entity]) -> _Entity | None:
    """The entity a mention stands for: for a pronoun, the one named last before it."""
    fit = [e for e in entities if not _clash(text, m, e)]
    if not fit or kind == "name":  # another name for it: explain with the main one
        return fit[0] if fit else None
    before = [(max(x for x in e.at if x < m.start), e) for e in fit if e.at[0] < m.start]
    if before:
        return max(before, key=lambda t: t[0])[1]
    return min(fit, key=lambda e: e.at[0])


def _follow(
    text: str, m: Mention, kind: str, cluster: dict[tuple[int, int], Mention], entities: list[_Entity], namer: _Namer
) -> tuple[_Entity, float] | None:
    """Walk the model's own links back from a mention until something is named.

    "his" -> "he" -> "Mr. Hilbery": the answer is the first name on this path, and
    it is only as sure as the weakest step. Names elsewhere in the cluster do not
    count. On LitBank the path is right in 85% of cases; when it ends without a
    name or description, a guess from the rest of the cluster is right in 17%.
    """
    if kind == "name":
        own = next((e for e in entities if m.start in e.at), None)
        if own and not _clash(text, m, own) and _informative(text, m, kind, (own.start, own.end), own.words):
            return own, m.confidence
    first, sure, seen, noun = m, m.confidence, {(m.start, m.end)}, None
    while m.prev and m.prev not in seen and m.prev in cluster:
        ref, m = m, cluster[m.prev]
        seen.add((m.start, m.end))
        what = namer.kind(m.start, m.end)
        if what == "name":
            e = next((e for e in entities if e.kind == "name" and m.start in e.at), None)
            other = kind == "name" and (
                e is None
                or _two_people(text, first, e)
                or _owner_of(text, first, e)
                or namer.unit(first.start, first.end) != namer.unit(e.start, e.end)
            )
            if e and not other and not _clash(text, ref, e):
                return e, sure
        elif what == "noun":
            a, b = _core(text, m.start, m.end)
            size = len(_content(text, a, b))
            if size >= 2 and b - a <= 120 and not _BROKEN.search(text, a, b):
                found = _Entity(a, b, 1.0, "noun", _content(text, a, b), (a,), 1)
                if not _clash(text, ref, found) and (noun is None or not _OWNER.match(text, a)):
                    noun = found, sure  # the earliest one wins: there the thing was introduced
        if m.prev:
            sure = min(sure, m.confidence)
    return noun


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
        text[x:y].lower() in rep_words - own
        and any(c.isupper() for c in text[x:y])
        and not _LEGAL_FORM.fullmatch(text[x:y])  # "Acme = Acme Inc" says nothing new
        for x, y in words(text, *rep)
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
    aliases = _aliases(text)
    defined = {text[x.ref_start : x.ref_end].lower() for x in aliases if x.confidence == 1.0}
    for cluster in clusters:
        entities = _entities(text, cluster, namer, min_confidence)
        table = {(m.start, m.end): m for m in cluster}
        linked = any(m.prev for m in cluster)  # the LLM resolver and tests may give plain groups
        per_chunk: dict[int, list[tuple[Mention, str, _Entity, float]]] = {}
        spelled: dict[int, list[frozenset[str]]] = {}
        for m in cluster:
            i = home(m.start)
            if i is not None:
                spelled.setdefault(i, []).append(_content(text, m.start, m.end))
            kind = namer.kind(m.start, m.end)
            if m.confidence < min_confidence or kind == "skip":
                continue
            if kind == "name" and _is_date(text, m):
                continue  # "June 30" says what it says
            if kind == "name" and _content(text, m.start, m.end) <= defined:
                continue  # the author wrote down what "SM" means, so the model has no say
            if linked:
                hit = _follow(text, m, kind, table, entities, namer)
            else:
                e = _pick(text, m, kind, entities) if entities else None
                hit = (e, min(m.confidence, e.confidence)) if e else None
            if hit is None or hit[1] < min_confidence:
                continue
            e, sure = hit
            if e.kind == "noun" and e.start >= m.start:
                continue  # a later description does not explain an earlier phrase
            if kind == "pronoun":
                pronoun_of[(m.start, m.end)] = (e.start, e.end, sure)
            if i is not None and _informative(text, m, kind, (e.start, e.end), e.words):
                per_chunk.setdefault(i, []).append((m, kind, e, sure))
        for i, usable in per_chunk.items():
            # Self-contained: the chunk already spells the entity out.
            usable = [u for u in usable if not any(u[2].words <= w for w in spelled[i])]
            if usable:  # earliest pronoun, else earliest phrase
                m, _, e, sure = min(usable, key=lambda u: (u[1] != "pronoun", u[0].start))
                found.setdefault(i, []).append(Link(m.start, m.end, e.start, e.end, sure))

    for link in aliases:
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
            found.setdefault(i, []).append(
                Link(m.start(), m.end(), link.ant_start, link.ant_end, link.confidence, "alias")
            )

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
        left = text[max(0, m.start() - 160) : m.start()].replace("(s)", "___")
        cut = max(left.rfind("\n"), left.rfind(". "), left.rfind(";"), left.rfind("("))
        base = max(0, m.start() - 160) + cut + 1
        # "Statement(s) of Work": the "(s)" is no word of its own.
        toks = [
            t
            for t in words(text, base, m.start())
            if text[t[0]].isalnum() and not (t[1] - t[0] == 1 and text[t[0] - 1 : t[0]] == "(")
        ]
        start = _match_initials(text, toks[-(len(letters) + 5) :], letters)
        if start is not None:
            a, b = _strip(text, start, m.start())
            out.setdefault(short, Link(m.start(1), m.end(1), a, b, 1.0, "alias"))
    edge = 0
    for m in _DEFINED.finditer(text):
        name = m.group(1).strip()
        # Stay inside the paragraph and after the previous definition.
        lo = max(edge, m.start() - 450, text.rfind("\n\n", 0, m.start()) + 1)
        edge = m.end()
        found = _definition(text, lo, m.start(), name) if name[:1].isupper() else None
        if found:
            out.setdefault(name, Link(m.start(1), m.start(1) + len(name), *found, DEFINED_CONFIDENCE, "alias"))
    return list(out.values())


def _definition(text: str, lo: int, hi: int, name: str) -> tuple[int, int] | None:
    """The thing that ``(the "name")`` at ``hi`` stands for, or None when that is not certain."""
    own = {w.lower() for w in re.findall(r"\w+", name)} - _STOP
    if name.lower().endswith("date"):
        d = _DATE.search(text, lo, hi)
        return _strip(text, d.start(), d.end()) if d else None
    # "Idan Maimon (Maimon)", "Distributor Agreement (the Agreement)": a shorter form of the words before it.
    run = _RUN.search(text, lo, hi)
    if run:
        a, b = _strip(text, run.start(), run.end())
        if lead := _LEAD.match(text[a:b]):
            a += lead.end()
        # "3M, E.I. DuPont De Nemours and Co. (DuPont)": the last item of the list.
        for comma in reversed([x.end() for x in re.finditer(r",\s+", text[a:b])]):
            if own < _content(text, a + comma, b):
                a += comma
                break
        if own and own < _content(text, a, b) and b - a <= 120:
            return a, b
    if re.sub(r".*\W", "", name.lower()) in _THINGS:
        return None
    # "Acme Inc., a Delaware corporation (the Company)": the company, not the state.
    orgs = []
    for o in _ORG.finditer(text, lo, hi):
        a = o.start()
        if lead := _LEAD.match(o.group()):
            a += lead.end()
        if re.search(r"\ban?\s+$", text[max(lo, a - 4) : a], re.IGNORECASE) and len(words(text, a, o.end())) <= 4:
            continue  # "a Delaware Corporation" is a description
        if {text[x:y].lower() for x, y in words(text, a, o.end())} <= _GENERIC:
            continue
        if o.end() - a >= 4:
            orgs.append((a, o.end()))
    while len(orgs) > 1 and _OWNED.search(text, orgs[-2][1], orgs[-1][0]):
        orgs.pop()
    if not orgs:
        return None
    a, b = orgs[-1]
    between = text[b:hi]
    if not _APPOSITION.match(between) or _VERB.search(between):
        return None
    a, b = _strip(text, a, b)
    return (a, b) if _content(text, a, b) - own else None


def _match_initials(text: str, toks: list[tuple[int, int]], letters: list[str]) -> int | None:
    """Schwartz-Hearst style check, strict on word starts."""
    for i in range(len(toks) - 1, -1, -1):
        first = text[slice(*toks[i])].lower()
        if first[0] != letters[0] or first in _STOP:
            continue
        k, inner, rest = 0, False, False
        for a, b in toks[i:]:
            w = text[a:b].lower()
            if k < len(letters) and w[0] == letters[k]:
                k += 1
                # "Quantum ElectroDynamics" style: later letters may sit inside a word.
                while k < len(letters) and letters[k] in w[1:] and not _starts_later(text, toks, b, letters[k]):
                    k, inner = k + 1, True
            elif w in _STOP:
                continue
            else:
                rest = True
                break
        # "selling, general and administrative expenses (SG&A)" may have a word left over,
        # "research, development and related expenses (R&D)" must not stop at "related".
        if k == len(letters) and not (inner and rest) and len(toks) - i >= 2:  # one word is not an expansion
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
    parts = [_squash(text[a:b].split("\n")[0]).strip("# ") for a, b in chunk.headings]
    parts = [p for p in parts if p and p not in own]
    if parts and parts[0] in title:
        del parts[0]
    if title:
        parts.insert(0, title)
    return " > ".join(parts)


def _squash(s: str) -> str:
    return " ".join(s.split())
