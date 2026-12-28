"""Stage 7: keeping track of which version of each document is in force.

When a new version arrives we never delete the old one. We recompute the
"timeline" of that document from the effective dates:

    v1  2024-01-01 → 2025-04-01   superseded
    v2  2025-04-01 → 2026-03-01   superseded
    v3  2026-03-01 → (open)        current

Each version's effective_to = the next version's effective_from. This UPDATE is
the "U" in CRUD. Working it out from the dates (instead of "the last file added
wins") means it stays correct even if files are ingested out of order or late.

Run:  python -m app.versions          print every document's timeline
"""
from datetime import date

from app.db import connect


def status_for(effective_from: date, effective_to: date | None, today: date) -> str:
    if effective_from > today:
        return "upcoming"                 # announced, but not in force yet
    if effective_to is not None and effective_to <= today:
        return "superseded"               # replaced by a newer version
    return "current"


def recompute_timeline(conn, document_id: str, today: date | None = None) -> list[tuple]:
    """Set effective_to and status for every version of one document."""
    today = today or date.today()
    versions = conn.execute(
        "SELECT id, version, effective_from FROM doc_versions "
        "WHERE document_id = %s ORDER BY effective_from, version",
        (document_id,),
    ).fetchall()
    timeline = []
    for i, (row_id, version, start) in enumerate(versions):
        end = versions[i + 1][2] if i + 1 < len(versions) else None   # next version's start
        status = status_for(start, end, today)
        conn.execute("UPDATE doc_versions SET effective_to = %s, status = %s WHERE id = %s",
                     (end, status, row_id))
        timeline.append((version, start, end, status))
    return timeline


def list_versions(conn) -> list[tuple]:
    return conn.execute(
        "SELECT document_id, version, effective_from, effective_to, status "
        "FROM doc_versions ORDER BY document_id, effective_from"
    ).fetchall()


if __name__ == "__main__":
    with connect() as conn:
        current_doc = None
        for doc, v, start, end, status in list_versions(conn):
            if doc != current_doc:
                print(f"\n{doc}")
                current_doc = doc
            print(f"  v{v}  {start} → {str(end) if end else '(open)':<10}  {status}")
