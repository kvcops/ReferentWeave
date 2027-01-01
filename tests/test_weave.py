import re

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
