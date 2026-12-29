"""Reranker: a cross-encoder re-orders search candidates and keeps the best k."""
from types import SimpleNamespace

import app.rerank as rr


def chunk(section, text):
    return SimpleNamespace(title="Guide", section=section, text=text)


class FakeModel:
    """Scores a pair by how many question words appear in the passage."""
    def predict(self, pairs):
        return [sum(w in p.lower() for w in q.lower().split()) for q, p in pairs]


def test_rerank_puts_the_best_match_first_and_keeps_k(monkeypatch):
    monkeypatch.setattr(rr, "get_reranker", lambda: FakeModel())
    chunks = [chunk("Concat", "concatenating objects"), chunk("Indicator", "merge indicator column"),
              chunk("Join", "joining on index")]
    out = rr.rerank("merge indicator", chunks, k=2)
    assert [c.section for c in out] == ["Indicator", "Concat"]       # ties keep search order
    assert len(out) == 2


def test_the_reranker_reads_the_section_title(monkeypatch):
    seen = []
    monkeypatch.setattr(rr, "get_reranker", lambda: SimpleNamespace(predict=lambda pairs: seen.extend(pairs) or [0] * len(pairs)))
    rr.rerank("q", [chunk("Merge result indicator", "body"), chunk("Other", "x")], k=1)
    assert "Merge result indicator" in seen[0][1] and "body" in seen[0][1]


def test_one_or_no_candidates_skip_the_model(monkeypatch):
    monkeypatch.setattr(rr, "get_reranker", lambda: (_ for _ in ()).throw(AssertionError("model loaded")))
    assert rr.rerank("q", [], k=5) == []
    one = [chunk("A", "a")]
    assert rr.rerank("q", one, k=5) == one
