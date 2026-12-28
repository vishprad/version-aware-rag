"""Database tests. They need Docker running (docker compose up -d).
They only add data if it's missing and never delete anything."""
from app.db import connect
from app.ingest import DEFAULT_FILES, ingest
from app.retrieve import search


def setup_module():
    ingest(DEFAULT_FILES)            # make sure the 43 chunks are stored


def test_all_chunks_are_stored():
    with connect() as c:
        assert c.execute("SELECT count(*) FROM doc_versions").fetchone()[0] == 4
        assert c.execute("SELECT count(*) FROM chunks").fetchone()[0] == 43


def test_ingesting_twice_adds_nothing():
    assert ingest(DEFAULT_FILES) == 0


def test_search_finds_the_right_topic():
    top = search("How many vacation days do I get?", k=3, plain=True)
    assert all(r.section == "4. Annual Vacation" for r in top)


def test_search_results_are_sorted_closest_first():
    results = search("How long must my password be?", k=5)
    assert results[0].document_id == "it-security-policy"
    distances = [r.distance for r in results]
    assert distances == sorted(distances)


def test_plain_search_ignores_versions():
    """The baseline problem, written down as a test: old versions come back too.
    In Part B, a new version-aware search will return only the current version."""
    versions = {r.version for r in search("How many vacation days do I get?", k=3, plain=True)}
    assert versions == {1, 2, 3}


def test_version_aware_search_returns_only_current_version():
    """Stage 8, the "after" to the test above: only versions in force today come back."""
    results = search("How many vacation days do I get?", k=5)
    assert len(results) == 5                                   # iterative scan keeps k results
    assert {r.version for r in results if r.document_id == "employee-handbook"} == {3}
    assert results[0].section == "4. Annual Vacation" and "25 days" in results[0].text


def test_as_of_search_returns_the_historical_version():
    from datetime import date
    results = search("How many vacation days?", k=3, as_of=date(2024, 6, 1))
    assert {r.version for r in results} == {1}
    assert "20 days" in results[0].text


def test_removed_section_is_not_found_today():
    results = search("Can I get my gym membership reimbursed?", k=5)
    assert not any("Gym" in r.section for r in results)
