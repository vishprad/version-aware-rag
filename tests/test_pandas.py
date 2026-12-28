"""Stage 12b tests: pandas corpus, library-version questions, hybrid search, corpus switch."""
from datetime import date

import pytest

import app.rag as rag
from app.db import CORPORA, connect, current_corpus, use_corpus
from app.pandas_docs import RELEASES, clean_inline, extract_pandas_version, rst_to_markdown
from app.retrieve import rrf, search


# ---- reStructuredText conversion ----
def test_rst_headings_become_sections_with_parent_context():
    rst = "Title\n=====\n\nIntro text here.\n\nDeprecations\n------------\n\nChained assignment\n^^^^^^^^^^^^^^^^^^\n\nIt warns now.\n"
    md = rst_to_markdown(rst, "T", {"document_id": "d", "version": 1})
    assert "## Deprecations › Chained assignment\n" in md and "It warns now." in md


def test_rst_version_directives_are_kept_as_plain_words():
    rst = "Page\n====\n\n.. versionadded:: 2.0\n\n.. deprecated:: 2.2.0\n\n   Aliases H are deprecated.\n"
    md = rst_to_markdown(rst, "T", {"document_id": "d", "version": 1})
    assert "New in version 2.0." in md and "Deprecated since version 2.2.0:" in md


def test_rst_roles_and_issue_numbers_are_cleaned():
    assert clean_inline("Removed :meth:`DataFrame.append` (:issue:`35407`)") == "Removed DataFrame.append"
    assert clean_inline("use :meth:`~pandas.DataFrame.map`") == "use map"
    assert clean_inline("see `the docs <https://x.org>`_ and ``df``") == "see the docs and `df`"


# ---- "in pandas 1.5" → as-of date ----
@pytest.mark.parametrize("question, expected", [
    ("How do I add a row in pandas 1.5?", ("1.5", RELEASES["1.5"])),
    ("What changed in version 2.0?", ("2.0", RELEASES["2.0"])),
    ("Is case_when in pandas 2.2.1?", ("2.2", RELEASES["2.2"])),
    ("Does pandas 2.1 have X?", ("2.1", RELEASES["2.1"])),
])
def test_extract_pandas_version(question, expected):
    assert extract_pandas_version(question) == expected


def test_unknown_newer_version_maps_to_latest_release_before_it():
    assert extract_pandas_version("in pandas 2.3?")[1] == RELEASES["2.2"]


def test_no_version_in_question():
    assert extract_pandas_version("How do I enable Copy-on-Write?") is None


# ---- hybrid search ----
def test_rrf_rewards_items_found_by_both_methods():
    assert rrf([[1, 2, 3], [3, 4, 5]])[0] == 3


def test_hybrid_keeps_each_methods_top_pick():
    """Bug found in Stage 12b: the alias table, #1 for keywords only, lost to chunks ~#10 in both lists."""
    with use_corpus("pandas"):
        found = search("Which offset alias means month end frequency in pandas 1.5?", k=5,
                       as_of=RELEASES["1.5"], hybrid=True)
    assert any('"M", "month end frequency"' in s.text for s in found)


def test_hybrid_finds_the_remote_work_section_for_c09():
    found = search("How often do I have to come to the office in person?", hybrid=True)
    assert any(s.section == "7. Remote Work" for s in found)


def test_hybrid_still_respects_the_version_filter():
    with use_corpus("pandas"):
        found = search("frequency alias hourly", k=8, as_of=RELEASES["2.0"], hybrid=True)
    assert found and all(s.effective_from <= str(RELEASES["2.0"]) for s in found)
    assert all(s.label != "pandas 2.2" for s in found)


# ---- corpus switch ----
def test_use_corpus_switches_database_and_resets():
    assert current_corpus.get() == "handbook"
    with use_corpus("pandas"):
        with connect() as c:
            assert c.execute("SELECT current_database()").fetchone()[0] == "rag_pandas"
    assert current_corpus.get() == "handbook"
    with pytest.raises(ValueError):
        with use_corpus("nope"):
            pass
    assert CORPORA["handbook"].endswith("/rag")


def test_pandas_question_uses_library_version_and_skips_conflicts(monkeypatch):
    seen = {}
    monkeypatch.setattr(rag, "generate", lambda s, u, **kw: seen.update(system=s, user=u) or "It is 'H' [1].")
    monkeypatch.setattr(rag, "find_conflicts", lambda *a, **kw: pytest.fail("no conflict check for pandas"))
    with use_corpus("pandas"):
        a = rag.answer("What is the frequency alias for hourly data in pandas 2.0?")
    assert a.library_version == "2.0" and a.as_of == date(2023, 4, 3)
    assert "pandas library" in seen["system"] and "about pandas 2.0" in seen["user"]
    assert all(s.effective_from <= "2023-04-03" for s in a.sources)


def test_pandas_change_questions_are_not_sent_to_the_handbook_change_log(monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda s, u, **kw: "x")
    with use_corpus("pandas"):
        a = rag.answer("What changed in pandas 2.0?")
    assert a.changes == [] and a.sources
