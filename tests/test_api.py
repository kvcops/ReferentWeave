import json

import httpx
import pytest
from conftest import DOC, FakeEmbedder, FakeReranker, FakeResolver, until
from fastapi.testclient import TestClient

from referentweave.answer import NOT_FOUND, check_citations, messages
from referentweave.api import create_app
from referentweave.engine import Engine
from referentweave.llm import LLM, LLMError, LLMResolver


@pytest.fixture
def client_for():
    open_clients = []

    def make(cfg, llm=None, **kw):
        e = Engine(cfg, embedder=FakeEmbedder(), reranker=FakeReranker(), resolver=FakeResolver())
        e.llm = llm
        c = TestClient(create_app(cfg, e), **kw)
        c.__enter__()
        assert e.wait_ready(5)
        open_clients.append(c)
        c.engine = e
        return c

    yield make
    for c in open_clients:
        c.__exit__(None, None, None)


def add(c, name="plan.md", data=DOC):
    r = c.post("/api/documents", files={"file": (name, data)})
    assert r.status_code == 202, r.text
    i = r.json()["id"]
    until(lambda: c.get(f"/api/documents/{i}").json()["status"] in ("ready", "failed"))
    return i


def events(r):
    return [
        (x.split("\n")[0][7:], json.loads(x.split("data: ", 1)[1]))
        for x in r.text.split("\n\n")
        if x.startswith("event")
    ]


def chat(*pieces, status=200):
    seen = []

    def handle(req):
        seen.append(json.loads(req.content))
        if status != 200:
            return httpx.Response(status)
        body = "".join(f"data: {json.dumps({'choices': [{'delta': {'content': p}}]})}\n\n" for p in pieces)
        return httpx.Response(200, text=body + "data: [DONE]\n\n")

    llm = LLM("http://llm/v1", "m", transport=httpx.MockTransport(handle))
    llm._wait = lambda *a: 0  # type: ignore[method-assign]
    return llm, seen


def test_quote_answer_with_bridge_to_the_name(client_for, cfg):
    c = client_for(cfg)
    add(c)
    ev = events(c.post("/api/ask", json={"query": "Why was Project Odyssey delayed?"}))
    assert [n for n, _ in ev] == ["sources", "done"]
    top, done = ev[0][1]["sources"][0], ev[1][1]
    assert top["bridges"][0]["text"] == "Project Odyssey was launched in January."
    assert done["mode"] == "quotes" and done["answer"].startswith("It was delayed by six months")
    text = c.get(f"/api/documents/{top['doc_id']}").json()["text"]
    q = done["quotes"][0]
    assert text[q["start"] : q["end"]] == q["text"]


def test_nothing_relevant_is_said_openly(client_for, cfg):
    c = client_for(cfg)
    assert events(c.post("/api/ask", json={"query": "anything"}))[-1][1]["answer"] == NOT_FOUND
    add(c)
    llm, seen = chat("should not be called")
    c.engine.llm = llm
    done = events(c.post("/api/ask", json={"query": "qwertz uiop"}))[-1][1]
    assert done["mode"] == "none" and not seen


def test_llm_answer_streams_and_sees_only_source_text(client_for, cfg):
    llm, seen = chat("Valves ", "leaked [1][9].")
    c = client_for(cfg, llm)
    add(c)
    ev = events(c.post("/api/ask", json={"query": "Why was Project Odyssey delayed?"}))
    assert [n for n, _ in ev] == ["sources", "delta", "delta", "done"]
    assert ev[-1][1]["answer"] == "Valves leaked [1]." and ev[-1][1]["cited"] == [1]
    assert "do not exist" in ev[-1][1]["warnings"][0]
    prompt = seen[0]["messages"][1]["content"]
    assert "It was delayed by six months" in prompt and "It = Project Odyssey" not in prompt
    assert 'Referenced text for "It": Project Odyssey was launched in January.' in prompt


@pytest.mark.parametrize("status", [401, 429, 500])
def test_llm_failure_falls_back_to_quotes(client_for, cfg, status):
    c = client_for(cfg, chat(status=status)[0])
    add(c)
    done = events(c.post("/api/ask", json={"query": "Why was Project Odyssey delayed?"}))[-1]
    assert done[0] == "done" and done[1]["mode"] == "quotes" and "exact quotes" in done[1]["warnings"][0]


def test_empty_llm_answer_falls_back(client_for, cfg):
    c = client_for(cfg, chat()[0])
    add(c)
    assert events(c.post("/api/ask", json={"query": "Why was Odyssey delayed?"}))[-1][1]["mode"] == "quotes"


def test_upload_names_cannot_escape(client_for, cfg, tmp_path):
    c = client_for(cfg)
    i = add(c, "../../../etc/evil.md", b"Some text.")
    assert c.get(f"/api/documents/{i}").json()["name"] == "evil.md"
    i = add(c, "..\\..\\win\\evil2.md", b"Other text.")
    assert c.get(f"/api/documents/{i}").json()["name"] == "evil2.md"
    assert not list(tmp_path.parent.glob("**/evil*"))


def test_input_limits(client_for, cfg):
    c = client_for(cfg.model_copy(update={"max_upload_mb": 1}))
    assert c.post("/api/documents", files={"file": ("a.txt", b"x" * (1024 * 1024 + 1))}).status_code == 413
    assert c.post("/api/documents", files={"file": ("a.txt", b"")}).status_code == 422
    for bad in ({"query": ""}, {"query": "  \x00 "}, {"query": "x" * 2001}, {"query": "x", "top_k": 0}, {}):
        assert c.post("/api/ask", json=bad).status_code == 422
    assert c.post("/api/search", content=b'{"query":"\\ud800 zebra"}').status_code in (200, 422)
    for m, p in (("get", ""), ("delete", ""), ("post", "/retry"), ("post", "/cancel")):
        assert getattr(c, m)(f"/api/documents/nope{p}").status_code == 404


def test_delete_then_conflicts(client_for, cfg):
    c = client_for(cfg)
    i = add(c)
    assert c.post(f"/api/documents/{i}/cancel").status_code == 409
    assert c.delete(f"/api/documents/{i}").status_code == 204
    assert c.get("/api/documents").json() == []


def test_token_guards_everything_but_health(client_for, cfg):
    from pydantic import SecretStr

    c = client_for(cfg.model_copy(update={"api_token": SecretStr("s3cret")}))
    assert c.get("/api/health").json()["auth"] is True
    assert c.get("/api/documents").status_code == 401
    assert c.get("/api/documents", headers={"Authorization": "Bearer w\u00f6rng".encode()}).status_code == 401
    assert c.get("/api/documents", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_not_ready_is_503(client_for, cfg):
    c = client_for(cfg)
    c.engine.searcher = None
    r = c.post("/api/ask", json={"query": "x"})
    assert r.status_code == 503 and r.headers["retry-after"]


def test_citation_check():
    assert check_citations("A [1, 2]. B [7].", 2)[:2] == ("A [1][2]. B.", [1, 2])
    assert "no citations" in check_citations("Sure.", 2)[2][0]
    assert check_citations(NOT_FOUND, 2) == (NOT_FOUND, [], [])


def test_table_columns_reach_the_model():
    src = {"n": 1, "doc_name": "a", "page": 2, "text": "| x | 3 |", "bridges": [],
           "links": [{"kind": "table_header", "ref": "", "ant": "| Name | Price |"}]}  # fmt: skip
    assert "Table columns: | Name | Price |" in messages("q", [src])[1]["content"]


def resolver(content, statuses=()):
    codes = iter(statuses)

    def handle(req):
        code = next(codes, 200)
        return httpx.Response(code, json={"choices": [{"message": {"content": content}}]} if code == 200 else None)

    llm = LLM("http://llm/v1", "m", transport=httpx.MockTransport(handle))
    llm._wait = lambda *a: 0  # type: ignore[method-assign]
    return LLMResolver(llm)


def test_llm_resolver_drops_everything_it_cannot_verify():
    text = "Project Odyssey launched. It was late. They left."
    links = [
        {"s": 1, "ref": "It", "a": 0, "name": "Project Odyssey", "p": 0.9},
        {"s": 2, "ref": "They", "a": 0, "name": "The Moon Agency", "p": 1},  # invented
        {"s": 1, "ref": "late", "a": 2, "name": "They", "p": 1},  # points forward
        {"s": 99, "ref": "It", "a": 0, "name": "Project", "p": 1},
        {"s": 1, "ref": "", "a": 0, "name": "Project", "p": 1},
        {"s": 1, "ref": "It", "a": 0, "name": "Project Odyssey", "p": "high"},
        {"s": 1, "ref": "It", "a": 0, "name": "Project Odyssey", "p": 7},
        "junk",
    ]
    got = resolver("```json\n" + json.dumps({"links": links}) + "\n```").resolve(text)
    assert [[text[m.start : m.end] for m in c] for c in got] == [["Project Odyssey", "It"]]


def test_llm_resolver_bad_json_and_retries():
    assert resolver("sorry, no").resolve("A b. C d.") == []
    assert resolver('{"links": null}', [429, 503]).resolve("A b. C d.") == []
    with pytest.raises(LLMError):
        resolver("{}", [401]).resolve("A b.")
    with pytest.raises(LLMError, match="not reachable"):
        resolver("{}", [500] * 9).resolve("A b.")
    assert resolver("{}").resolve("") == []


def test_footnotes_in_a_source_cannot_pass_for_our_citations():
    from referentweave.answer import messages

    s = {"n": 1, "doc_name": "a", "page": None, "text": "Oxygen leaked.[2][168]", "bridges": [], "links": []}
    sent = messages("Why?", [s])[1]["content"]
    assert "[2]" not in sent and "(footnote 168)" in sent
