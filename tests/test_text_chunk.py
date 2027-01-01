import itertools

from hypothesis import given, settings
from hypothesis import strategies as st

from referentweave.chunk import chunk
from referentweave.parse import markdown
from referentweave.text import canonicalize, sentences, words

prose = st.text(alphabet=st.sampled_from("ab Z.!?\n,1()\"'\u00e9\u4e2d\U0001f9f5#|-`*"), max_size=600)


def split(t):
    return [t[a:b] for a, b in sentences(t)]


def test_canonicalize_removes_hidden_characters_and_is_stable():
    raw = "\ufeffcafe\u0301\u200b soft\u00adhy\r\n\r\n\r\n\r\nnext\x00\ud800 "
    once = canonicalize(raw)
    assert once.startswith("caf\u00e9 softhy\n\nnext")
    assert canonicalize(once) == once
    once.encode("utf-8")  # no lone surrogates left


def test_sentences_keep_abbreviations_numbers_and_initials_together():
    assert split("Dr. Rao met Acme Inc. in Pune. It paid $3.5 million.") == [
        "Dr. Rao met Acme Inc. in Pune.",
        "It paid $3.5 million.",
    ]
    assert split("J. K. Rowling wrote it. See Fig. 3 for more.") == ["J. K. Rowling wrote it.", "See Fig. 3 for more."]
    assert split('He said "Stop!" Then he left.') == ['He said "Stop!"', "Then he left."]
    assert split("") == [] and split(" \n\n ") == []


@given(prose)
def test_sentences_cover_every_visible_character_once(t):
    spans = sentences(t)
    assert all(a < b for a, b in spans)
    assert all(x[1] <= y[0] for x, y in itertools.pairwise(spans))
    covered = {i for a, b in spans for i in range(a, b)}
    assert all(i in covered for i, c in enumerate(t) if not c.isspace())


def test_words_split_clitics():
    t = "Dehner's team didn't pay $1,200.50 to U.S. firms"
    assert [t[a:b] for a, b in words(t)] == [
        "Dehner", "'s", "team", "did", "n't", "pay", "$", "1,200.50", "to", "U.S.", "firms",
    ]  # fmt: skip


@settings(max_examples=200)
@given(prose, st.integers(20, 120))
def test_chunks_lose_nothing_and_never_overlap(raw, limit):
    p = markdown(raw)
    chunks = chunk(p.text, p.blocks, max_chars=limit, min_chars=10)
    assert all(x.end <= y.start for x, y in itertools.pairwise(chunks))
    covered = {i for c in chunks for i in range(c.start, c.end)}
    assert all(i in covered for i, c in enumerate(p.text) if not c.isspace())


def test_sections_are_not_mixed_and_breadcrumbs_follow():
    body = "Alpha beta gamma delta. " * 12
    p = markdown(f"# Top\n\n## One\n\n{body}\n\n## Two\n\n{body}")
    chunks = chunk(p.text, p.blocks, 400)
    last = [p.text[a:b] for a, b in chunks[-1].headings]
    assert last == ["# Top", "## Two"]
    assert not any("## One" in (s := p.text[c.start : c.end]) and "## Two" in s for c in chunks)


def test_long_table_parts_link_to_header_without_copying_it():
    rows = "\n".join(f"| item {i} | {i * 7} |" for i in range(60))
    p = markdown(f"Intro text here.\n\n| Name | Price |\n|---|---|\n{rows}\n\nAfter.")
    chunks = chunk(p.text, p.blocks, 300)
    later = [c for c in chunks if c.links]
    assert len(later) >= 3
    x = later[0].links[0]
    assert x.kind == "table_header" and p.text[x.ant_start : x.ant_end] == "| Name | Price |"
    assert "Price" not in p.text[later[0].start : later[0].end]


def test_one_word_longer_than_the_limit():
    p = markdown("x" * 5000)
    chunks = chunk(p.text, p.blocks, 1000)
    assert sum(c.end - c.start for c in chunks) == 5000 and max(c.end - c.start for c in chunks) <= 1000
