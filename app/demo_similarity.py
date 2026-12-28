"""Stage 2 demo: search all 43 chunks in memory, without a database yet.

Run:  python -m app.demo_similarity
      python -m app.demo_similarity "your own question here"

This is exactly what the database will do for us in Stage 3, just slower:
embed every chunk, embed the question, and rank the chunks by similarity.
"""
import sys
from pathlib import Path

import numpy as np

from app.chunking import chunk_document
from app.embed import embed_query, embed_texts

FILES = ["data/handbook/v1.md", "data/handbook/v2.md", "data/handbook/v3.md", "data/it_policy.md"]
QUESTIONS = [
    "How many vacation days do I get?",
    "How much time off do I get each year?",      # no shared keyword with "vacation"
    "Can I get my gym membership reimbursed?",    # removed in v3
    "How many days can I work from home?",
    "How long must my password be?",
]

chunks = [c for f in FILES for c in chunk_document(Path(f))]
chunk_vectors = embed_texts([c.text for c in chunks])      # 43 rows x 384 numbers

questions = sys.argv[1:] or QUESTIONS
for q in questions:
    scores = chunk_vectors @ embed_query(q)                # similarity to every chunk at once
    top = np.argsort(-scores)[:3]                          # the 3 highest scores
    print(f'\nQ: "{q}"')
    for rank, i in enumerate(top, 1):
        c = chunks[i]
        short = "IT policy" if c.document_id == "it-security-policy" else f"Handbook v{c.version}"
        print(f"  {rank}. {scores[i]:.3f}  {short:<12} | {c.section}")
