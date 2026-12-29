"""Stage 2: turn text into embeddings (lists of numbers that capture meaning).

Model: bge-small-en-v1.5 for search (all-MiniLM-L6-v2 until 2026-12-30). Both are small (~100 MB),
free, run on your Mac, and turn any text into 384 numbers. Texts with similar meaning get
similar numbers, even if they use different words.

Two jobs, two settings:
- SEARCH (chunks and questions, EMBEDDING_MODEL in .env). bge-small-en-v1.5 is trained for search
  and wants a short instruction in front of the QUESTION (not the chunks).
- COMPARE (the contradiction checker): always all-MiniLM-L6-v2, because its similarity
  thresholds (0.45 / 0.40) were measured on MiniLM's scale. Swapping the search model
  must not quietly change the conflict warnings.
"""
import os
from functools import lru_cache

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")                   # search
COMPARE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"                                 # contradictions
EMBEDDING_DIM = 384   # how many numbers this model produces per text (both models: 384)
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "        # bge only


@lru_cache(maxsize=2)          # load each model once, then reuse it
def get_model(name: str = MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(name)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Many texts -> one row of 384 numbers per text.

    normalize_embeddings=True scales every row to length 1. Then "how similar
    are A and B" is just A·B (a dot product), which is the cosine similarity.
    """
    return get_model().encode(texts, normalize_embeddings=True, batch_size=32)


def embed_query(question: str) -> np.ndarray:
    """One question -> 384 numbers. Same model as the chunks, so they're comparable."""
    prefix = QUERY_INSTRUCTION if "bge" in MODEL_NAME.lower() else ""
    return embed_texts([prefix + question])[0]


def embed_compare(texts: list[str]) -> np.ndarray:
    """For the contradiction checker: always MiniLM (see the note at the top)."""
    return get_model(COMPARE_MODEL).encode(texts, normalize_embeddings=True, batch_size=32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity: 1.0 = same meaning, about 0 = unrelated."""
    return float(np.dot(a, b))
