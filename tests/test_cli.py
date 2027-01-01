import pytest
from conftest import FakeEmbedder, FakeReranker, FakeResolver

import referentweave.engine as engine_mod
from referentweave import cli


class BrokenReranker:
    def score(self, query, texts, batch_size=32):
        raise RuntimeError("boom")


@pytest.mark.parametrize("judge", [FakeReranker, BrokenReranker])
def test_ask_answers_with_and_without_a_working_reranker(monkeypatch, capsys, cfg, tmp_path, judge):
    real = engine_mod.Engine
    monkeypatch.setattr(
        engine_mod,
        "Engine",
        lambda c: real(c, embedder=FakeEmbedder(), reranker=judge(), resolver=FakeResolver()),
    )
    f = tmp_path / "plan.txt"
    f.write_text("Project Odyssey was launched in January.\n\nFuel valve leaks delayed the launch by six months.")
    assert cli._ask(cfg, "fuel valve leaks", [f]) == 0
    out = capsys.readouterr()
    assert "Fuel valve leaks delayed the launch" in out.out.split("\n")[0]
    assert ("Reranker failed" in out.err) == (judge is BrokenReranker)


def test_ask_names_a_missing_file(cfg, capsys, tmp_path):
    assert cli._ask(cfg, "x", [tmp_path / "none.pdf"]) == 2
    assert "none.pdf" in capsys.readouterr().err
