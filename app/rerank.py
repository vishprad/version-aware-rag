"""Reranking: a second, more careful reading of the search results.

Search (meaning + keywords) is fast because it never reads the question and a chunk TOGETHER:
each chunk was turned into numbers once, at ingest time, and search only compares numbers.
That's why it can miss: "rows that don't match after a merge" and the section
"Merge result indicator" share almost no words and only roughly the same meaning.

A cross-encoder reads the question and one chunk side by side, word against word, and scores
how well the chunk answers the question. Too slow for 1,250 chunks, fine for 20 candidates:
search proposes, the reranker decides the order, we keep the top k.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2, trained on real search queries (Bing, MS MARCO), ~90 MB.
"""
from functools import lru_cache

from sentence_transformers import CrossEncoder

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 20          # how many search results the reranker reads


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL)


def passage(chunk) -> str:
    """What the reranker reads: the section title tells it what the chunk is about."""
    return f"{chunk.title} › {chunk.section}\n{chunk.text}"


def rerank(question: str, chunks: list, k: int) -> list:
    """Re-order chunks by the cross-encoder's score and keep the best k."""
    if len(chunks) <= 1:
        return chunks[:k]
    scores = get_reranker().predict([(question, passage(c)) for c in chunks])
    order = sorted(range(len(chunks)), key=lambda i: -float(scores[i]))
    return [chunks[i] for i in order[:k]]
