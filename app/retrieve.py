"""Retrieval = find the chunks closest in meaning to a question.

Stage 3: plain search over every chunk (all versions mixed).
Stage 8: version-aware search: only chunks from versions in force on the
         as-of date (today, or a date mentioned in the question).
Stage 12b: hybrid search (optional): meaning search + keyword search, merged with
         Reciprocal Rank Fusion. Embeddings miss exact phrases in tables
         ('"M", "month end frequency"'); keyword search catches them.
Reranking (optional, after hybrid): a cross-encoder re-reads the top 20 candidates
         next to the question and picks the best k (app/rerank.py).

Run:  python -m app.retrieve "How many vacation days do I get?"            (version-aware)
      python -m app.retrieve --plain "How many vacation days do I get?"    (baseline)
"""
import sys
from dataclasses import dataclass
from datetime import date

from app.db import connect
from app.embed import embed_query
from app.rerank import CANDIDATES, rerank as rerank_chunks


@dataclass
class Retrieved:
    text: str
    section: str
    title: str
    document_id: str
    version: int
    effective_from: str
    distance: float      # 0 = same meaning; similarity = 1 - distance
    effective_to: str | None = None
    status: str = ""
    label: str = ""      # Stage 12b: "pandas 2.2" (empty for the handbook)


COLUMNS = """c.text, c.section, d.title, d.document_id, d.version, d.effective_from,
       c.embedding <=> %(q)s AS distance, d.effective_to, d.status, d.label"""

PLAIN_SQL = f"""
SELECT {COLUMNS}
FROM chunks c
JOIN doc_versions d ON d.id = c.doc_version_id
ORDER BY c.embedding <=> %(q)s
LIMIT %(k)s
"""

# Only versions in force on the as-of date:
#   started on or before it, AND (never ended, OR ended after it)
AS_OF_SQL = f"""
SELECT {COLUMNS}
FROM chunks c
JOIN doc_versions d ON d.id = c.doc_version_id
WHERE d.effective_from <= %(as_of)s
  AND (d.effective_to IS NULL OR d.effective_to > %(as_of)s)
ORDER BY c.embedding <=> %(q)s
LIMIT %(k)s
"""


# Stage 12b: keyword search with the same version filter. plainto_tsquery joins the words with AND
# (all words must appear); we swap AND for OR so a chunk needs only SOME of the words, and
# ts_rank_cd ranks chunks with more (and closer together) matching words higher.
KEYWORD_SQL = """
SELECT c.id
FROM chunks c
JOIN doc_versions d ON d.id = c.doc_version_id
CROSS JOIN (SELECT replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery AS query) t
WHERE c.tsv @@ t.query
  AND d.effective_from <= %(as_of)s
  AND (d.effective_to IS NULL OR d.effective_to > %(as_of)s)
ORDER BY ts_rank_cd(c.tsv, t.query) DESC
LIMIT %(n)s
"""

VECTOR_IDS_SQL = """
SELECT c.id
FROM chunks c
JOIN doc_versions d ON d.id = c.doc_version_id
WHERE d.effective_from <= %(as_of)s
  AND (d.effective_to IS NULL OR d.effective_to > %(as_of)s)
ORDER BY c.embedding <=> %(q)s
LIMIT %(n)s
"""

BY_IDS_SQL = f"""
SELECT {COLUMNS}, c.id
FROM chunks c
JOIN doc_versions d ON d.id = c.doc_version_id
WHERE c.id = ANY(%(ids)s)
"""

RRF_K = 60   # standard constant: dampens the gap between rank 1 and rank 2


def rrf(rankings: list[list[int]]) -> list[int]:
    """Reciprocal Rank Fusion: score = sum of 1/(60 + rank) over the lists an item appears in.
    Being near the top of EITHER list helps; being in BOTH helps most. No score tuning needed."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores, key=lambda i: -scores[i])


def hybrid_search(question: str, k: int = 5, as_of: date | None = None,
                  rerank: bool = False) -> list[Retrieved]:
    q, as_of = embed_query(question), as_of or date.today()
    keep = CANDIDATES if rerank else k            # with a reranker: hand it 20 candidates, keep k later
    n = max(k * 4, keep)                          # each method proposes 4x more than we keep
    with connect() as conn:
        conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        vec = [r[0] for r in conn.execute(VECTOR_IDS_SQL, {"q": q, "as_of": as_of, "n": n})]
        kw = [r[0] for r in conn.execute(KEYWORD_SQL, {"question": question, "as_of": as_of, "n": n})]
        # RRF favours chunks found by BOTH methods, so a chunk ranked #1 by only one method
        # (the alias table, found by keywords alone) lost to chunks ranked ~#10 by both.
        # Rule: each method's own top pick is always kept; RRF fills the remaining places.
        must = list(dict.fromkeys(lst[0] for lst in (vec, kw) if lst))
        top = (must + [i for i in rrf([vec, kw]) if i not in must])[:keep]
        rows = {r[-1]: r for r in conn.execute(BY_IDS_SQL, {"q": q, "ids": top})}
    found = [Retrieved(r[0], r[1], r[2], r[3], r[4], str(r[5]), float(r[6]),
                       str(r[7]) if r[7] else None, r[8], r[9]) for r in (rows[i] for i in top)]
    return rerank_chunks(question, found, k) if rerank else found


def search(question: str, k: int = 5, as_of: date | None = None, plain: bool = False,
           hybrid: bool = False, rerank: bool = False) -> list[Retrieved]:
    """plain=True: Stage 3 baseline. Otherwise filter to versions in force on as_of (default today).
    hybrid=True (Stage 12b): version filter + meaning search + keyword search.
    rerank=True (with hybrid): a cross-encoder picks the best k of the top 20."""
    if hybrid and not plain:
        return hybrid_search(question, k, as_of, rerank)
    q = embed_query(question)
    with connect() as conn:
        if plain:
            rows = conn.execute(PLAIN_SQL, {"q": q, "k": k}).fetchall()
        else:
            # The HNSW index finds close vectors FIRST and the WHERE filter runs AFTER.
            # If most close vectors are from old versions, the filter can leave fewer
            # than k results. Iterative scan (pgvector 0.8+) makes the index keep
            # searching until k rows pass the filter. SET LOCAL = this transaction only.
            conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            rows = conn.execute(AS_OF_SQL, {"q": q, "k": k, "as_of": as_of or date.today()}).fetchall()
    return [Retrieved(r[0], r[1], r[2], r[3], r[4], str(r[5]), float(r[6]),
                      str(r[7]) if r[7] else None, r[8], r[9]) for r in rows]


if __name__ == "__main__":
    from app.dates import extract_as_of
    args = sys.argv[1:]
    plain = "--plain" in args
    question = " ".join(a for a in args if a != "--plain") or "How many vacation days do I get?"
    as_of, from_q = extract_as_of(question)
    mode = "PLAIN (all versions)" if plain else f"VERSION-AWARE, as of {as_of}" + (" (from question)" if from_q else " (today)")
    print(f'Q: "{question}"\nMode: {mode}\n')
    for i, r in enumerate(search(question, as_of=as_of, plain=plain), 1):
        print(f"{i}. distance {r.distance:.3f} | {r.title} v{r.version} [{r.status}] | {r.section}")
        print(f"   {r.text.splitlines()[1][:100]}...\n")
