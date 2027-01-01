import re

import pytest

from referentweave.types import Chunk, Mention
from referentweave.weave import notes, terms, weave


def setup(text, *clusters, **kw):
    """Mentions are given as (words, occurrence) or (words, occurrence, confidence)."""
    chunks = [Chunk(m.start(), m.end()) for m in re.finditer(r"[^\n]+", text)]
    built = []
    for cluster in clusters:
        ms = []
        for item in cluster:
            needle, n, conf = (*item, 1.0)[:3] if isinstance(item, tuple) else (item, 0, 1.0)
            span = [m.span() for m in re.finditer(rf"(?<!\w){re.escape(needle)}(?!\w)", text)][n]
            ms.append(Mention(*span, conf))
        built.append(sorted(ms, key=lambda m: m.start))
    weave(text, chunks, built, **kw)
    return [notes(text, c) for c in chunks]


def test_pronoun_in_later_chunk_gets_the_name():
    assert setup("Project Odyssey launched.\n\nIt was delayed.", ["Project Odyssey", "It"]) == [
        "",
        "It = Project Odyssey",
    ]


def test_no_note_when_the_chunk_already_says_the_name():
    t = "Project Odyssey launched.\n\nProject Odyssey slipped. It was late."
    assert setup(t, ["Project Odyssey", ("Project Odyssey", 1), "It"]) == ["", ""]


def test_weak_links_are_dropped():
    assert setup("Denver Broncos won.\n\nThey left.", ["Denver Broncos", ("They", 0, 0.47)]) == ["", ""]


def test_weak_antecedent_cannot_become_the_name():
    t = "Acme Corp grew.\n\nGlobex Industrial Holdings Group fell.\n\nIt recovered."
    got = setup(t, ["Acme Corp", ("Globex Industrial Holdings Group", 0, 0.4), "It"])
    assert got[2] == "It = Acme Corp"


def test_entity_named_only_later_still_resolves():
    assert setup("It was late.\n\nProject Odyssey slipped.", ["It", "Project Odyssey"])[0] == "It = Project Odyssey"


def test_pronoun_only_cluster_gives_nothing():
    assert setup("It rained.\n\nIt poured.", ["It", ("It", 1)]) == ["", ""]


def test_speaker_words_are_ignored():
    assert setup("Maria Lopez spoke.\n\nI agree.", ["Maria Lopez", "I"]) == ["", ""]


def test_nested_pronoun_in_antecedent_is_followed():
    t = "NovaTech Inc. grew fast.\n\nSales of their cloud platform rose.\n\nIt doubled."
    got = setup(t, ["NovaTech Inc", "their"], ["their cloud platform", "It"])
    assert got[2] == "It = their cloud platform; their = NovaTech Inc"


def test_name_is_cut_before_clauses_and_modifiers():
    t = "The Aurora Plant, which opened in 1990 near the old river port, grew.\n\nIt closed."
    got = setup(t, ["The Aurora Plant, which opened in 1990 near the old river port", "It"])
    assert got[1] == "It = The Aurora Plant"


def test_short_name_expands_but_same_name_does_not():
    t = "Graham Twigg wrote a book.\n\nTwigg argued.\n\nThe city of Warsaw grew.\n\nWarsaw is big."
    got = setup(t, ["Graham Twigg", ("Twigg", 1)], ["The city of Warsaw", ("Warsaw", 1)])
    assert got[1] == "Twigg = Graham Twigg"
    assert got[3] == ""


def test_acronyms_and_defined_terms():
    t = (
        'The Service Level Agreement (SLA) binds Acme Rocket Corporation (the "Licensee").\n\n'
        "The Licensee must meet the SLA.\n\nThe SLA ends. SLAB is not SLA."
    )
    got = setup(t)
    assert got[0] == ""
    assert set(got[1].split("; ")) == {"Licensee = Acme Rocket Corporation", "SLA = Service Level Agreement"}
    assert got[2] == "SLA = Service Level Agreement"


def test_parentheses_that_are_not_definitions():
    t = "Sales rose in Europe (EU) and Asia (see Table 2).\n\nThe EU grew. (USA) came first."
    assert setup(t)[1] == ""


def test_limit_and_stable_terms():
    names = ["Alpha Corp", "Beta Corp", "Gamma Corp"]
    t = "Alpha Corp, Beta Corp and Gamma Corp met.\n\nit spoke, they spoke, he spoke."
    text_chunks = setup(t, *[[n, p] for n, p in zip(names, ["it", "they", "he"], strict=True)], max_links=2)
    assert text_chunks[1].count("=") == 2


def test_every_note_is_a_quote_from_the_source():
    t = "Project Odyssey launched.\n\nIt broke."
    c = Chunk(27, len(t))
    weave(t, [Chunk(0, 25), c], [[Mention(0, 15), Mention(27, 29)]])
    assert all(line in t for line in terms(t, c).split("\n"))
    assert t[c.start : c.end] == "It broke."


def test_capitalised_topic_word_is_a_name_even_if_also_written_small():
    t = (
        "We propose the Transformer, a new model. Here the Transformer is fast, and the Transformer is small.\n\n"
        "The Transformer uses attention.\n\nWe trained a 4-layer transformer with many heads."
    )
    cluster = [("the Transformer", 0), ("The Transformer", 0), ("a 4-layer transformer with many heads", 0)]
    assert setup(t, cluster) == ["", "", ""]


def test_later_description_does_not_explain_an_earlier_phrase():
    t = "the plant closed.\n\nan old steel plant near town burned.\n\nit was sold."
    assert setup(t, ["the plant", "an old steel plant near town", "it"]) == [
        "",
        "",
        "it = an old steel plant near town",
    ]


def test_same_notes_in_every_process():
    """Python shuffles set order per process. Ties must not depend on it."""
    import os
    import subprocess
    import sys

    code = (
        "from referentweave.weave import weave, notes\n"
        "from referentweave.types import Chunk, Mention\n"
        "t='Alpha Beta met Gamma Delta and Epsilon Zeta.\\n\\nIt left.'\n"
        "c=Chunk(t.index('It'), len(t))\n"
        "ms=[Mention(t.index(n), t.index(n)+len(n)) for n in ('Alpha Beta','Gamma Delta','Epsilon Zeta','It')]\n"
        "weave(t,[Chunk(0,44),c],[ms]); print(notes(t,c))"
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": str(i)}, capture_output=True, text=True
        ).stdout
        for i in range(6)
    }
    assert len(runs) == 1 and "It = " in runs.pop()


@pytest.mark.parametrize(
    ("source", "term", "full"),
    [
        ('made between Electric City Corp., a Delaware corporation ("Company") and', "Company", "Electric City Corp."),
        (
            'and Electric City of Illinois LLC ("Distributor") this 7th day',
            "Distributor",
            "Electric City of Illinois LLC",
        ),
        (
            'Foo Inc. and Bar, Ltd., with offices at 1 Main St., Boulder, CO 80301 USA (the "Buyer")',
            "Buyer",
            "Bar, Ltd.",
        ),
        ('Kid Co. Ltd., a subsidiary of Parent Holdings Inc. (the "Vendor")', "Vendor", "Kid Co. Ltd."),
        ('by Idan Maimon ("Maimon")', "Maimon", "Idan Maimon"),
        ('THIS DISTRIBUTOR AGREEMENT (this "Agreement")', "Agreement", "DISTRIBUTOR AGREEMENT"),
        ('beginning on March 11, 2015 (the "Effective Date")', "Effective Date", "March 11, 2015"),
        ("the Office of Foreign Assets Control (OFAC)", "OFAC", "Office of Foreign Assets Control"),
        ("each Statement(s) of Work (SOW)", "SOW", "Statement(s) of Work"),
    ],
)
def test_definitions_found_in_real_contracts(source, term, full):
    from referentweave.weave import _aliases

    found = {source[x.ref_start : x.ref_end]: source[x.ant_start : x.ant_end] for x in _aliases(source)}
    assert found == {term: full}


@pytest.mark.parametrize(
    "source",
    [
        'an office in Madrid, Spain ("Sponsor")',
        'at 7377 E. Doubletree Ranch Road, Suite 270, Scottsdale, Arizona 85258 ("TDA")',
        'organized in the State of Delaware (the "Company")',
        'a New York Corporation ("Provider")',
        'bought from Acme Inc., the shares listed below ("Shares")',
        'Acme Inc. shall keep a bank account ("Reserve")',
        'Force Majeure Event (the "Affected Party")',
    ],
)
def test_unclear_definitions_are_left_alone(source):
    from referentweave.weave import _aliases

    assert _aliases(source) == []


def test_italic_markers_around_a_name():
    """Plain-text novels write italics as _Name_. This once crashed the whole document."""
    text = "_Pequod_ sailed at noon.\n\nShe was old. _It_ leaked."
    chunks = [Chunk(0, 24), Chunk(26, len(text))]
    at = text.index("She")
    for ship in (Mention(0, 8), Mention(1, 7)):
        for c in chunks:
            c.links = []
        weave(text, chunks, [[ship, Mention(at, at + 3)]])
        assert "Pequod" in notes(text, chunks[1])


def _say(text, *parts):
    """Mentions by text, each linked to the one before it in ``parts``; '^' starts a new chain."""
    out, prev, pos = [], None, 0
    for name, conf in parts:
        at = text.index(name, pos)
        pos = at + 1
        out.append(Mention(at, at + len(name), conf, prev))
        prev = (at, at + len(name))
    return out


def _two(text):
    cut = text.index("\n\n")
    return [Chunk(0, cut), Chunk(cut + 2, len(text))]


def test_note_follows_the_link_path_not_the_most_popular_name():
    """Two people glued into one cluster: each pronoun keeps the name it was linked to."""
    text = "Jemima Pinkerton sat. Amelia Sedley came. Amelia Sedley left.\n\nShe herself was sad."
    a, b = text.index("Jemima"), text.index("Amelia")
    c2 = text.index("Amelia", b + 1)
    she = text.index("She")
    cluster = [
        Mention(a, a + 16),
        Mention(b, b + 13, 0.9, (a, a + 16)),
        Mention(c2, c2 + 13, 0.9, (b, b + 13)),
        Mention(she, she + 3, 0.95, (a, a + 16)),
    ]
    chunks = weave(text, _two(text), [cluster])
    assert notes(text, chunks[1]) == "She = Jemima Pinkerton"


def test_confidence_is_the_weakest_step_of_the_path():
    text = "Charles Wilcox came. He sat. He ate.\n\nHe slept."
    parts = [("Charles Wilcox", 1.0), ("He", 0.4), ("He", 0.99), ("He", 0.99)]
    assert weave(text, _two(text), [_say(text, *parts)])[1].links == []
    good = weave(text, _two(text), [_say(text, *[(n, max(c, 0.8)) for n, c in parts])])[1].links
    assert [x.confidence for x in good] == [0.8]


def test_no_guess_when_the_path_names_nothing():
    text = "He came. Charles Wilcox came.\n\nHe slept."
    he, name, last = 0, text.index("Charles"), text.rindex("He")
    cluster = [Mention(he, 2), Mention(name, name + 14, 0.9, (he, 2)), Mention(last, last + 2, 0.9, (he, 2))]
    assert weave(text, _two(text), [cluster])[1].links == []


@pytest.mark.parametrize(
    ("first", "ref"),
    [
        ("Aunt Polly", "his"),
        ("Mr. Darcy", "She"),
        ("Mrs. Bennet", "It"),
        ("Miss Brooke", "Mr. Brooke"),
        ("Mr. Woodhouse", "Mr. Weston"),
        ("Someone else", "He"),
        ("She became queen", "her"),
    ],
)
def test_impossible_pairs_get_no_note(first, ref):
    text = f"{first} arrived early.\n\n{ref} was there."
    assert weave(text, _two(text), [_say(text, (first, 1.0), (ref, 0.99))])[1].links == []


def test_titles_are_not_cut_off():
    text = "Mr. Hilbery spoke.\n\nHe sat."
    chunks = weave(text, _two(text), [_say(text, ("Mr. Hilbery", 1.0), ("He", 0.99))])
    assert notes(text, chunks[1]) == "He = Mr. Hilbery"


@pytest.mark.parametrize(
    ("first", "ref", "note"),
    [
        ("3M Belgium", "3M", None),
        ("3M Company", "3M", None),
        ("3M Company", "3M Belgium", None),
        ("the Seventh Circuit", "The Eighth Circuit court", None),
        ("Phase 1 of Atlas", "Phase 2", None),
        ("June 30, 2023 and December 31, 2022", "June 30", None),
        ("3M's Annual Report", "3M", None),
        ("June 30, 2023", "That day", "That day = June 30, 2023"),
    ],
)
def test_near_names_are_different_things(first, ref, note):
    text = f"Shares of 3M Company rose. Then {first} came up.\n\n{ref} was there."
    a, b = text.index(f"Then {first}") + 5, text.rindex(ref)
    cluster = [Mention(a, a + len(first), 1.0), Mention(b, b + len(ref), 0.99, (a, a + len(first)))]
    assert (notes(text, weave(text, _two(text), [cluster])[1]) or None) == note


def test_pronoun_stops_at_the_company_and_not_at_its_subsidiary():
    text = "3M Company grew. 3M Belgium shrank. Later 3M hired.\n\nIts staff cheered."
    a, b, c = text.index("3M Belgium"), text.index("3M hired"), text.index("Its")
    cluster = [
        Mention(a, a + 10, 1.0),
        Mention(b, b + 2, 0.99, (a, a + 10)),
        Mention(c, c + 3, 0.99, (b, b + 2)),
    ]
    assert notes(text, weave(text, _two(text), [cluster])[1]) == "Its = 3M"


def test_a_statement_is_not_a_name():
    text = "3M acquired Aearo Technologies in 2008.\n\nIts sales rose."
    a = text.index("Its")
    got = weave(text, _two(text), [[Mention(0, 30, 1.0), Mention(a, a + 3, 0.99, (0, 30))]])[1]
    assert notes(text, got) == "Its = 3M"


@pytest.mark.parametrize(
    ("before", "name", "full"),
    [
        ("The Quarterly Report of 3M Company", "Company", "3M Company"),
        ("Suits name 3M, E.I. DuPont De Nemours and Co.", "DuPont", "E.I. DuPont De Nemours and Co."),
    ],
)
def test_definition_leaves_out_what_stands_before_the_name(before, name, full):
    text = f'{before} ("{name}") is here.\n\nThe {name} grew.'
    assert notes(text, weave(text, _two(text), [])[1]) == f"{name} = {full}"


@pytest.mark.parametrize(
    ("full", "short"),
    [
        ("research, development and related expenses", "R&D"),
        ("Selling, general and administrative expenses", "SG&A"),
        ("property, plant and equipment", "PP&E"),
    ],
)
def test_accounting_acronyms(full, short):
    text = f"We book {full} ({short}) yearly.\n\nThe {short} rose."
    assert notes(text, weave(text, _two(text), [])[1]) == f"{short} = {full}"


def test_the_authors_definition_beats_the_model():
    text = "The service module (SM) and the Apollo Lunar Module flew.\n\nThe SM's tank broke."
    a, b = text.index("the Apollo"), text.index("The SM's")
    chunks = weave(text, _two(text), [[Mention(a, a + 23, 1.0), Mention(b, b + 8, 1.0, (a, a + 23))]])
    assert notes(text, chunks[1]) == "SM = service module"
