"""RAG tests. Most replace the real LLM with a fake one ("monkeypatch"), so they're
fast and give the same result every time. We test OUR code, not llama3.2's mood."""
import app.rag as rag
from app.retrieve import Retrieved


def fake_source(text, section="4. Annual Vacation", version=3):
    return Retrieved(text=f"{section}\n{text}", section=section, title="Kestrel Handbook",
                     document_id="employee-handbook", version=version,
                     effective_from="2026-03-01", distance=0.2)


def test_prompt_numbers_every_source():
    p = rag.build_prompt("Q?", [fake_source("A"), fake_source("B")])
    assert "[1] Kestrel Handbook, section 4. Annual Vacation\nA" in p
    assert "[2] Kestrel Handbook" in p
    assert p.endswith("Question: Q?")


def test_baseline_prompt_hides_version_and_date():
    """Plain RAG on purpose: the LLM is not told which version is current (Stage 9 adds it)."""
    p = rag.build_prompt("Q?", [fake_source("25 days", version=3)])
    assert "v3" not in p and "2026-03-01" not in p


def test_citations_are_read_from_the_answer(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda q, k, **kw: [fake_source("A"), fake_source("B")])
    monkeypatch.setattr(rag, "generate", lambda s, u: "It is 25 days [2]. See also [1] and [9].")
    a = rag.answer("How many vacation days?")
    assert a.cited == [1, 2]          # [9] ignored: there is no source 9


def test_no_citation_when_not_found(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda q, k, **kw: [fake_source("A")])
    monkeypatch.setattr(rag, "generate", lambda s, u: rag.NOT_FOUND)
    assert rag.answer("Dress code?").cited == []


def test_real_llm_refuses_question_not_in_documents():
    """One real end-to-end call (needs Ollama + Docker)."""
    a = rag.answer("What is the capital of France?")
    assert rag.NOT_FOUND in a.text


# ---- Stage 9: attribution ----
from datetime import date  # noqa: E402


def versioned_source(version, start, end, status, text="20 days"):
    return Retrieved(text=f"4. Annual Vacation\n{text}", section="4. Annual Vacation",
                     title="Kestrel Analytics Employee Handbook", document_id="employee-handbook",
                     version=version, effective_from=start, distance=0.2, effective_to=end, status=status)


def test_source_label_shows_version_and_dates():
    assert rag.source_label(versioned_source(3, "2026-03-01", None, "current")) == \
        "Employee Handbook v3, in force from 2026-03-01 (current)"
    assert rag.source_label(versioned_source(2, "2025-04-01", "2026-03-01", "superseded")) == \
        "Employee Handbook v2, in force 2025-04-01 to 2026-03-01 (superseded)"


def test_attributed_prompt_states_versions_and_as_of_date():
    p = rag.build_attributed_prompt("Vacation in 2025?",
                                    [versioned_source(2, "2025-04-01", "2026-03-01", "superseded")],
                                    date(2025, 12, 31))
    assert "[1] Employee Handbook v2, in force 2025-04-01 to 2026-03-01" in p
    assert "rules in force on 2025-12-31" in p


def test_refusal_rule_comes_before_attribution_rule():
    """Bug found in Stage 9: 'always start with According to...' made the model invent a dress code.
    Deciding whether the sources answer the question must come first."""
    prompt = rag.ATTRIBUTED_SYSTEM_PROMPT
    assert prompt.index(rag.NOT_FOUND) < prompt.index("According to")


def test_version_aware_answer_uses_attributed_prompt(monkeypatch):
    seen = {}
    monkeypatch.setattr(rag, "search", lambda q, k, **kw: [versioned_source(3, "2026-03-01", None, "current", "25 days")])
    monkeypatch.setattr(rag, "generate", lambda s, u: seen.update(system=s, user=u) or "25 days [1].")
    rag.answer("How many vacation days?")
    assert seen["system"] == rag.ATTRIBUTED_SYSTEM_PROMPT and "v3, in force from 2026-03-01" in seen["user"]
    rag.answer("How many vacation days?", plain=True)
    assert seen["system"] == rag.SYSTEM_PROMPT and "v3" not in seen["user"]


def test_copied_dots_from_the_prompt_example_are_removed():
    """llama3.2 sometimes writes the prompt example's '...' literally."""
    from app.rag import remove_copied_dots
    assert remove_copied_dots("According to the Employee Handbook v3 (effective 2026-03-01), ... [2], Employees may claim $750.") \
        == "According to the Employee Handbook v3 (effective 2026-03-01) [2], employees may claim $750."
    normal = "According to the Employee Handbook v3 (effective 2026-03-01), you get 25 days [1]."
    assert remove_copied_dots(normal) == normal
