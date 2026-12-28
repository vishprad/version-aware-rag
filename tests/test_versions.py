"""Stage 7 tests: the version timeline. Database tests run inside a transaction
that is rolled back, so the real data is never changed."""
from datetime import date
from pathlib import Path

from app.db import connect
from app.ingest import DEFAULT_FILES, ingest, ingest_file
from app.versions import list_versions, recompute_timeline, status_for


def setup_module():
    ingest(DEFAULT_FILES)


def test_status_for():
    today = date(2026, 12, 27)
    assert status_for(date(2026, 3, 1), None, today) == "current"
    assert status_for(date(2024, 1, 1), date(2025, 4, 1), today) == "superseded"
    assert status_for(date(2027, 1, 1), None, today) == "upcoming"
    assert status_for(date(2026, 3, 1), date(2027, 1, 1), today) == "current"   # replaced next month


def test_handbook_timeline():
    with connect() as conn:
        rows = {(d, v): (s, e, st) for d, v, s, e, st in list_versions(conn)}
    assert rows[("employee-handbook", 1)] == (date(2024, 1, 1), date(2025, 4, 1), "superseded")
    assert rows[("employee-handbook", 2)] == (date(2025, 4, 1), date(2026, 3, 1), "superseded")
    assert rows[("employee-handbook", 3)] == (date(2026, 3, 1), None, "current")
    assert rows[("it-security-policy", 1)][2] == "current"


def test_exactly_one_current_version_per_document():
    with connect() as conn:
        counts = conn.execute("SELECT document_id, count(*) FROM doc_versions "
                              "WHERE status = 'current' GROUP BY document_id").fetchall()
    assert all(n == 1 for _, n in counts)


def test_old_versions_are_kept_not_deleted():
    with connect() as conn:
        per_version = dict(conn.execute(
            "SELECT d.version, count(*) FROM chunks c JOIN doc_versions d ON d.id = c.doc_version_id "
            "WHERE d.document_id = 'employee-handbook' GROUP BY d.version").fetchall())
    assert per_version == {1: 12, 2: 13, 3: 12}


def test_out_of_order_ingestion_gives_same_timeline():
    conn = connect()
    try:
        conn.execute("DELETE FROM chunks; DELETE FROM doc_versions;")
        for f in ["data/handbook/v3.md", "data/handbook/v1.md", "data/handbook/v2.md"]:
            ingest_file(conn, Path(f))
        timeline = recompute_timeline(conn, "employee-handbook")
        assert [(v, st) for v, _, _, st in timeline] == [(1, "superseded"), (2, "superseded"), (3, "current")]
    finally:
        conn.rollback()
        conn.close()


def test_future_version_is_upcoming_and_old_one_stays_current():
    conn = connect()
    try:
        conn.execute("INSERT INTO doc_versions (document_id, title, version, effective_from, source_path) "
                     "VALUES ('employee-handbook', 'Handbook', 4, '2027-06-01', 'future.md')")
        timeline = recompute_timeline(conn, "employee-handbook", today=date(2026, 12, 27))
        assert timeline[-2][3] == "current" and timeline[-1][3] == "upcoming"
    finally:
        conn.rollback()
        conn.close()
