"""Tests for the grading code itself. A broken grader gives wrong scores silently,
which is worse than no grader at all."""
from eval.run_eval import contains, keyword_correct, load_questions, retrieval_scores
from app.retrieve import Retrieved


def src(version, section="4. Annual Vacation", doc="employee-handbook"):
    return Retrieved("t", section, "Handbook", doc, version, "2026-03-01", 0.2)


def test_contains_matches_whole_terms_only():
    assert contains("You get 20 days.", "20")
    assert not contains("Effective 2024-01-01", "20")     # '20' inside '2024' must not count
    assert contains("It costs $40 per month", "$40")
    assert not contains("It costs $400", "$40")


def test_keyword_correct_needs_new_fact_and_rejects_old_one():
    q = {"expect_any": ["25"], "expect_none": ["20 days"]}
    assert keyword_correct(q, "You get 25 days [1].")
    assert not keyword_correct(q, "You get 20 days [1].")
    assert not keyword_correct(q, "It was 20 days, now 25.")   # mentions the outdated fact


def test_citation_numbers_are_ignored_by_keyword_check():
    q = {"expect_any": ["3"], "expect_none": []}
    assert not keyword_correct(q, "Ask your manager [3].")     # [3] is a citation, not the fact


def test_retrieval_scores():
    q = {"doc": "employee-handbook", "version": 3, "section": "Vacation"}
    s = retrieval_scores(q, [src(2), src(3), src(1)])
    assert s == {"retrieval_hit": 1, "top1_right_version": 0, "wrong_version_share": 0.67}


def test_question_file_is_valid():
    qs = load_questions()
    assert len(qs) >= 50
    assert len({q["id"] for q in qs}) == len(qs)               # ids are unique
    for q in qs:
        assert q["category"] in {"changed", "removed", "unchanged", "as_of", "not_in_docs"}
        assert q["question"] and q["reference"]


def test_remote_questions_accept_fully_remotely():
    """Bug found in Stage 8: 'fully remotely' was graded wrong because only 'fully remote' was listed."""
    q = next(q for q in load_questions() if q["id"] == "c05")
    assert keyword_correct(q, "Employees may work fully remotely [1].")


def test_attribution_metric():
    from eval.run_eval import attributed
    q = {"category": "changed", "doc": "employee-handbook", "version": 3}
    assert attributed(q, "According to the Employee Handbook v3 (effective 2026-03-01), 25 days [1].") == 1
    assert attributed(q, "According to the Employee Handbook v2, 20 days.") == 0
    assert attributed({**q, "category": "not_in_docs"}, "anything") == ""
