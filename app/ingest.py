"""Stage 3: ingestion = putting documents into the database.

For each file: chunk it -> embed every chunk -> INSERT the label row and the chunk rows.
(INSERT is the "Create" in CRUD.)

Run:  python -m app.ingest            add all files (skips ones already added)
      python -m app.ingest --reset    empty the database first, then add all
"""
import sys
from pathlib import Path

from app.chunking import chunk_document
from app.db import connect, create_tables
from app.embed import embed_texts
from app.changes import rebuild_change_log
from app.versions import recompute_timeline

DEFAULT_FILES = ["data/handbook/v1.md", "data/handbook/v2.md", "data/handbook/v3.md", "data/it_policy.md"]


def ingest_file(conn, path: Path) -> int:
    chunks = chunk_document(path)
    first = chunks[0]

    # 0) the document row, shared by all versions (Stage 7)
    conn.execute("INSERT INTO documents (document_id, title) VALUES (%s, %s) "
                 "ON CONFLICT (document_id) DO UPDATE SET title = EXCLUDED.title",
                 (first.document_id, first.title))

    # 1) the label row. ON CONFLICT DO NOTHING = skip if this version is already stored
    row = conn.execute(
        """INSERT INTO doc_versions (document_id, title, version, effective_from, source_path, label)
           VALUES (%s, %s, %s, %s, %s, %s)
           ON CONFLICT (document_id, version) DO NOTHING
           RETURNING id""",
        (first.document_id, first.title, first.version, first.effective_from, str(path), first.label),
    ).fetchone()
    if row is None:
        print(f"  skip {path} (already in the database)")
        return 0
    doc_version_id = row[0]

    # 2) the chunk rows: text + embedding, each pointing to the label row
    vectors = embed_texts([c.text for c in chunks])
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO chunks (doc_version_id, section, chunk_index, text, embedding)
               VALUES (%s, %s, %s, %s, %s)""",
            [(doc_version_id, c.section, c.chunk_index, c.text, v) for c, v in zip(chunks, vectors)],
        )
    print(f"  added {path}: {len(chunks)} chunks")

    # 3) Stage 7: a new version may replace an older one. Never delete: re-stamp the timeline.
    for version, start, end, status in recompute_timeline(conn, first.document_id):
        print(f"      v{version}: {start} → {end or '(open)'}  {status}")

    # 4) Stage 10: rebuild this document's change log (derived data, safe to overwrite)
    n = rebuild_change_log(conn, first.document_id)
    if n:
        print(f"      change log: {n} section changes across versions")
    return len(chunks)


def ingest(paths: list[str], reset: bool = False) -> int:
    create_tables(reset=reset)
    total = 0
    with connect() as conn:          # one transaction: everything is saved together at the end
        for p in paths:
            total += ingest_file(conn, Path(p))
    return total


if __name__ == "__main__":
    reset = "--reset" in sys.argv
    files = [a for a in sys.argv[1:] if not a.startswith("--")] or DEFAULT_FILES
    n = ingest(files, reset=reset)
    print(f"done: {n} new chunks saved")
