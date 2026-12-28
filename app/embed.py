"""Stage 2: turn text into embeddings (lists of numbers that capture meaning).

Model: all-MiniLM-L6-v2. It's small (about 90 MB), free, runs on your Mac, and turns
any text (up to 256 tokens) into 384 numbers. Texts with similar meaning get
similar numbers, even if they use different words.
"""
import os
from functools import lru_cache

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM = 384   # how many numbers this model produces per text


@lru_cache(maxsize=1)          # load the model once, then reuse it
def get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Many texts -> one row of 384 numbers per text.

    normalize_embeddings=True scales every row to length 1. Then "how similar
    are A and B" is just A·B (a dot product), which is the cosine similarity.
    """
    return get_model().encode(texts, normalize_embeddings=True, batch_size=32)


def embed_query(question: str) -> np.ndarray:
    """One question -> 384 numbers. Same model as the chunks, so they're comparable."""
    return embed_texts([question])[0]


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity: 1.0 = same meaning, about 0 = unrelated."""
    return float(np.dot(a, b))
