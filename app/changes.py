"""Stage 10: the change log ("track changes" between consecutive versions).

For each pair of consecutive versions of a document (v1→v2, v2→v3):
  1. align sections by NAME, ignoring numbers ("9. Expenses" == "10. Expenses")
  2. label each one: added | removed | modified   (unchanged ones are skipped)
  3. for modified sections, list the exact words that changed ("20" → "25")
and store the result in the `changes` table.

The change log is DERIVED data: it can always be rebuilt from the versions, so we
simply overwrite it (upsert). The documents themselves are never deleted.

Run:  python -m app.changes                       latest changes of every document
      python -m app.changes employee-handbook 2   changes that version 2 introduced
"""
import re
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher

from app.db import connect

SCHEMA = """
CREATE TABLE IF NOT EXISTS changes (
    id            SERIAL PRIMARY KEY,
    document_id   TEXT NOT NULL,
    from_version  INT  NOT NULL,
    to_version    INT  NOT NULL,
    effective_from DATE NOT NULL,          -- when the change took effect (= to_version's start)
    section       TEXT NOT NULL,           -- section name without its number
    change_type   TEXT NOT NULL,           -- added | removed | modified
    summary       TEXT NOT NULL,           -- e.g. '"20" → "25"'
    old_text      TEXT,
    new_text      TEXT,
    UNIQUE (document_id, from_version, to_version, section)
);
"""


@dataclass
class Change:
    section: str
    change_type: str
    summary: str
    old_text: str | None
    new_text: str | None


def section_name(section: str) -> str:
    """'10. Expenses' -> 'Expenses'"""
    return re.sub(r"^\d+\.\s*", "", section).strip()


FILLER = {"a", "an", "and", "at", "be", "can", "for", "in", "of", "on", "or", "per", "the", "to", "with"}


def word_diff(old: str, new: str, max_words: int = 12) -> str:
    """Describe what changed, word by word: '"20" → "25"; added "..."'."""
    a, b = old.split(), new.split()

    def short(words):
        s = " ".join(words)
        return s if len(words) <= max_words else " ".join(words[:max_words]) + " …"

    parts = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag == "replace":
            old_w, new_w = a[i1:i2], b[j1:j2]
            # a lone number is unclear ("12" → "16"), so add the next shared word ("weeks")
            if (len(old_w) <= 2 and i2 < len(a) and j2 < len(b) and a[i2] == b[j2]
                    and a[i2].lower().strip(".,;") not in FILLER):
                old_w, new_w = old_w + [a[i2]], new_w + [b[j2]]
            parts.append(f'"{short(old_w)}" → "{short(new_w)}"')
        elif tag == "delete":
            parts.append(f'removed "{short(a[i1:i2])}"')
        elif tag == "insert":
            parts.append(f'added "{short(b[j1:j2])}"')
    return "; ".join(parts)


def diff_sections(old: dict[str, str], new: dict[str, str]) -> list[Change]:
    """old/new: {section name: section text}. Returns only what changed, in reading order."""
    changes = []
    for name in list(new) + [n for n in old if n not in new]:
        if name not in old:
            changes.append(Change(name, "added", "new section", None, new[name]))
        elif name not in new:
            changes.append(Change(name, "removed", "section removed", old[name], None))
        elif old[name] != new[name]:
            changes.append(Change(name, "modified", word_diff(old[name], new[name]), old[name], new[name]))
    return changes


def sections_of(conn, document_id: str, version: int) -> dict[str, str]:
    """Rebuild each section's text from its chunks (a long section may span several)."""
    rows = conn.execute(
        "SELECT c.section, c.text FROM chunks c JOIN doc_versions d ON d.id = c.doc_version_id "
        "WHERE d.document_id = %s AND d.version = %s ORDER BY c.chunk_index",
        (document_id, version),
    ).fetchall()
    out: dict[str, str] = {}
    for section, text in rows:
        body = text.split("\n", 1)[1] if "\n" in text else ""
        name = section_name(section)
        out[name] = (out[name] + " " + body) if name in out else body
    return out


def rebuild_change_log(conn, document_id: str) -> int:
    conn.execute(SCHEMA)
    versions = conn.execute(
        "SELECT version, effective_from FROM doc_versions WHERE document_id = %s ORDER BY effective_from",
        (document_id,),
    ).fetchall()
    total = 0
    for (v_old, _), (v_new, start) in zip(versions, versions[1:]):
        for ch in diff_sections(sections_of(conn, document_id, v_old), sections_of(conn, document_id, v_new)):
            conn.execute(
                """INSERT INTO changes (document_id, from_version, to_version, effective_from, section,
                                        change_type, summary, old_text, new_text)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (document_id, from_version, to_version, section) DO UPDATE
                   SET change_type = EXCLUDED.change_type, summary = EXCLUDED.summary,
                       old_text = EXCLUDED.old_text, new_text = EXCLUDED.new_text,
                       effective_from = EXCLUDED.effective_from""",
                (document_id, v_old, v_new, start, ch.section, ch.change_type, ch.summary, ch.old_text, ch.new_text),
            )
            total += 1
    return total


def get_changes(conn, document_id: str | None = None, to_version: int | None = None) -> list[dict]:
    """Changes introduced by `to_version` (default: each document's latest version)."""
    conn.execute(SCHEMA)
    rows = conn.execute(
        """SELECT c.document_id, d.title, c.from_version, c.to_version, c.effective_from,
                  c.section, c.change_type, c.summary, c.old_text, c.new_text
           FROM changes c
           JOIN documents d ON d.document_id = c.document_id
           WHERE (%(doc)s::text IS NULL OR c.document_id = %(doc)s)
             AND c.to_version = COALESCE(%(v)s, (SELECT max(to_version) FROM changes x
                                                 WHERE x.document_id = c.document_id))
           ORDER BY c.document_id, c.id""",
        {"doc": document_id, "v": to_version},
    ).fetchall()
    keys = ["document_id", "title", "from_version", "to_version", "effective_from", "section", "change_type",
            "summary", "old_text", "new_text"]
    return [dict(zip(keys, r)) | {"effective_from": str(r[4])} for r in rows]


if __name__ == "__main__":
    doc = sys.argv[1] if len(sys.argv) > 1 else None
    ver = int(sys.argv[2]) if len(sys.argv) > 2 else None
    with connect() as conn:
        for c in get_changes(conn, doc, ver):
            print(f"{c['document_id']} v{c['from_version']}→v{c['to_version']} (effective {c['effective_from']}) "
                  f"| {c['change_type']:<8} | {c['section']}: {c['summary']}")
