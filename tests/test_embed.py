"""Checks that embeddings behave as we expect: right size, and similar meaning = higher score."""
import numpy as np

from app.embed import EMBEDDING_DIM, embed_query, embed_texts, similarity


def test_embedding_has_384_numbers():
    assert embed_query("hello").shape == (EMBEDDING_DIM,)


def test_embeddings_are_normalized():
    v = embed_texts(["one", "two"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-3)


def test_similar_meaning_scores_higher_than_unrelated():
    q = embed_query("How much time off do I get?")
    vacation = embed_query("Employees receive 25 days of paid vacation per year.")
    password = embed_query("Passwords must be at least 14 characters long.")
    assert similarity(q, vacation) > similarity(q, password)
