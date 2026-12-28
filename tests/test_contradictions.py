"""Stage 11 tests: contradiction detection between current documents."""
from fastapi.testclient import TestClient

import app.rag as rag
from app.api import app
from app.contradictions import Conflict, contradiction_scores, find_conflicts, scan, split_sentences, warning_text
from app.ingest import DEFAULT_FILES, ingest
from app.retrieve import Retrieved


def setup_module():
    ingest(DEFAULT_FILES)


def chunk(doc, section, body):
    return Retrieved(f"{section}\n{body}", section, doc.title(), doc, 1, "2025-01-01", 0.3)


def test_split_sentences_drops_title_and_tiny_fragments():
    assert split_sentences("1. Title\nFirst real sentence here. Ok. Second real sentence here!") == \
        ["First real sentence here.", "Second real sentence here!"]


def test_nli_scores_a_number_conflict_high_and_a_paraphrase_low():
    s = contradiction_scores([("The stipend is $750.", "The stipend is $500."),
                              ("Request vacation two weeks in advance.", "Vacation requests need two weeks' notice.")])
    assert s[0] > 0.8 and s[1] < 0.2


def test_same_document_chunks_are_never_compared():
    a = chunk("handbook", "1. A", "Employees may work fully remotely, without approval.")
    b = chunk("handbook", "2. B", "Employees must work on-site at least 3 days per week.")
    assert find_conflicts([a, b]) == []


def test_conflict_between_two_documents_is_found_with_source_numbers():
    a = chunk("handbook", "8. Equipment", "Remote employees may claim a one-time home office stipend of $750.")
    b = chunk("it-policy", "5. Equipment", "Remote employees may claim a one-time home office stipend of $500.")
    found = find_conflicts([a, b], "How much is the home office stipend?")
    assert len(found) == 1 and (found[0].source_a, found[0].source_b) == (1, 2)


def test_off_topic_conflicts_are_dropped_for_a_question():
    a = chunk("handbook", "8. Equipment", "Remote employees may claim a one-time home office stipend of $750.")
    b = chunk("it-policy", "5. Equipment", "Remote employees may claim a one-time home office stipend of $500.")
    assert find_conflicts([a, b], "How long must my password be?") == []


def test_corpus_scan_finds_exactly_the_two_planted_conflicts():
    found = {frozenset({c.section_a, c.section_b}) for c in scan()}
    assert found == {frozenset({"7. Remote Work", "4. Network Access and On-site Work"}),
                     frozenset({"8. Equipment and Home Office", "5. Home Office Equipment"})}


def test_warning_text_is_added_by_code_even_if_the_llm_ignores_the_conflict(monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda s, u, **kw: "The stipend is $750 [2].")
    a = rag.answer("How much is the home office stipend?")
    assert a.conflicts and "CONFLICT between" in rag.build_attributed_prompt(a.question, a.sources, a.as_of, a.conflicts)
    assert "These current documents disagree" in a.text and "$500" in a.text


def test_no_warning_when_there_is_no_conflict(monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda s, u, **kw: "25 days [1].")
    a = rag.answer("How many vacation days do I get?")
    assert a.conflicts == [] and a.text == "25 days [1]."
    assert warning_text([]) == ""


def test_warning_text_lists_both_sides():
    c = Conflict("Doc A", "1. X", "It is red.", "Doc B", "2. Y", "It is blue.", 0.99, 1, 2)
    w = warning_text([c])
    assert "Doc A, 1. X [1]" in w and "Doc B, 2. Y [2]" in w


def test_conflicts_endpoint():
    r = TestClient(app).get("/conflicts")
    assert r.status_code == 200 and len(r.json()) == 2
