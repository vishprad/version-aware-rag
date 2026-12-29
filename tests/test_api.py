"""API tests. TestClient calls the endpoints directly, without starting a server.
The LLM is replaced by a fake, so these run fast and always give the same result."""
from fastapi.testclient import TestClient

import app.api as api
from app.rag import Answer
from app.retrieve import search

client = TestClient(api.app)


def test_health_reports_chunk_count():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["chunks_in_database"] == 43


def test_ask_returns_answer_and_numbered_sources(monkeypatch):
    def fake_answer(question, k, plain=False, as_of=None, **kw):
        return Answer(question, "It is 3 months [1].", search(question, k=k, plain=plain), cited=[1])
    monkeypatch.setattr(api, "answer", fake_answer)

    r = client.post("/ask", json={"question": "How long is probation?", "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "It is 3 months [1]."
    assert [s["number"] for s in body["sources"]] == [1, 2, 3]
    assert body["sources"][0]["cited"] is True and body["sources"][1]["cited"] is False
    assert "version" in body["sources"][0] and "effective_from" in body["sources"][0]


def test_ask_rejects_bad_input():
    assert client.post("/ask", json={"question": "hi"}).status_code == 422       # too short
    assert client.post("/ask", json={"question": "valid question", "k": 99}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422                       # missing


def test_ingest_skips_already_stored_files():
    r = client.post("/ingest", json={})
    assert r.json() == {"new_chunks": 0, "total_chunks": 43}


def test_ingest_missing_file_gives_404():
    assert client.post("/ingest", json={"paths": ["data/nope.md"]}).status_code == 404


def test_reranker_is_on_by_default_and_needs_hybrid(monkeypatch):
    seen = []
    def fake_answer(question, k, plain=False, as_of=None, **kw):
        seen.append(kw)
        return Answer(question, "ok", [], cited=[])
    monkeypatch.setattr(api, "answer", fake_answer)
    client.post("/ask", json={"question": "How long is probation?"})
    client.post("/ask", json={"question": "How long is probation?", "hybrid": False})
    assert seen[0]["rerank"] is True and seen[1]["rerank"] is False
