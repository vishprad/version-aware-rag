"""Stage 10 tests: the change log."""
from fastapi.testclient import TestClient

import app.rag as rag
from app.api import app
from app.changes import diff_sections, get_changes, section_name, word_diff
from app.db import connect
from app.ingest import DEFAULT_FILES, ingest


def setup_module():
    ingest(DEFAULT_FILES)


def test_section_name_ignores_numbering():
    assert section_name("10. Expenses") == section_name("9. Expenses") == "Expenses"


def test_word_diff_adds_a_meaningful_context_word():
    assert word_diff("receive 12 weeks of leave", "receive 16 weeks of leave") == '"12 weeks" → "16 weeks"'


def test_word_diff_skips_filler_context_words():
    """Bug found in Stage 10: '$200 can' → '$300 can' confused the summary."""
    assert word_diff("under $200 can be claimed", "under $300 can be claimed") == '"$200" → "$300"'


def test_diff_sections_labels_added_removed_modified_and_skips_unchanged():
    old = {"Vacation": "20 days", "Gym": "$40", "Probation": "3 months"}
    new = {"Vacation": "25 days", "Learning": "$1,000", "Probation": "3 months"}
    got = {c.section: c.change_type for c in diff_sections(old, new)}
    assert got == {"Vacation": "modified", "Learning": "added", "Gym": "removed"}


def test_change_log_matches_the_changes_we_planted():
    with connect() as conn:
        v2 = {c["section"]: c["change_type"] for c in get_changes(conn, "employee-handbook", 2)}
        v3 = {c["section"]: c["change_type"] for c in get_changes(conn, "employee-handbook", 3)}
    assert v2 == {"Parental Leave": "modified", "Remote Work": "modified",
                  "Equipment and Home Office": "modified", "Learning Budget": "added"}
    assert v3 == {"Annual Vacation": "modified", "Remote Work": "modified", "Expenses": "modified",
                  "Learning Budget": "modified", "Gym Membership Reimbursement": "removed"}
    # renumbered but unchanged sections (e.g. "Code of Conduct" 12 → 11) are NOT reported


def test_change_questions_are_detected():
    for q in ["What changed in the last handbook update?", "What's new in version 3?",
              "What are the differences between v1 and v2?", "What changes were made to the IT policy?"]:
        assert rag.is_change_question(q), q
    for q in ["How many vacation days do I get?", "Can I work remotely?"]:
        assert not rag.is_change_question(q), q


def test_which_document():
    assert rag.which_document("What changed in the IT policy?") == "it-security-policy"
    assert rag.which_document("What changed in the handbook?") == "employee-handbook"


def test_change_question_is_answered_from_the_change_log(monkeypatch):
    seen = {}
    monkeypatch.setattr(rag, "generate", lambda s, u, **kw: seen.update(user=u) or "Vacation went up [1].")
    a = rag.answer("What changed in version 2?")
    assert a.sources == [] and len(a.changes) == 4 and a.cited == [1]
    assert "Old version: v1  New version: v2" in seen["user"]


def test_plain_mode_never_uses_the_change_log(monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda s, u, **kw: "x")
    assert rag.answer("What changed in the last update?", plain=True).changes == []


def test_get_changes_endpoint():
    r = TestClient(app).get("/changes", params={"document_id": "employee-handbook", "to_version": 2})
    assert r.status_code == 200 and len(r.json()) == 4
