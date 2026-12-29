"""Re-embed every chunk with the current search model (EMBEDDING_MODEL), in both collections.

Needed after changing the embedding model: chunk numbers and question numbers must come from
the same model. Text, versions and the full-text index are unchanged.

Run:  EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 python -m app.reembed
"""
from app.db import connect, use_corpus
from app.embed import MODEL_NAME, embed_texts


def reembed(corpus: str) -> int:
    with use_corpus(corpus), connect() as conn:
        rows = conn.execute("SELECT id, text FROM chunks ORDER BY id").fetchall()
        vectors = embed_texts([t for _, t in rows])
        with conn.cursor() as cur:
            cur.executemany("UPDATE chunks SET embedding = %s WHERE id = %s",
                            [(v, i) for (i, _), v in zip(rows, vectors)])
        conn.execute("REINDEX INDEX chunks_embedding_idx")
    return len(rows)


if __name__ == "__main__":
    for corpus in ("handbook", "pandas"):
        print(f"{corpus}: re-embedded {reembed(corpus)} chunks with {MODEL_NAME}")
