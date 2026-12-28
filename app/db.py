"""Stage 3: the database tables.

Two tables, like two drawers in a filing cabinet:

  doc_versions   one row per document file (v1, v2, v3, IT policy)
                 holds the "label": title, version, effective date
  chunks         one row per chunk (flashcard): its text + its 384 numbers,
                 and which doc_versions row it came from

Each chunk points to its document row with doc_version_id instead of copying
the label 43 times. Stage 7 added version columns (effective_to, status)
to doc_versions, so every chunk gets them for free, plus a documents table.
"""
import os
from contextlib import contextmanager
from contextvars import ContextVar

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from app.embed import EMBEDDING_DIM

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")

# Stage 12b: two corpora, each in its own database on the same Postgres server, so the pandas
# docs can never leak into handbook answers (and the handbook eval stays comparable).
#   handbook → .../rag        pandas → .../rag_pandas
CORPORA = {"handbook": DATABASE_URL, "pandas": DATABASE_URL.rsplit("/", 1)[0] + "/rag_pandas"}
current_corpus: ContextVar[str] = ContextVar("current_corpus", default="handbook")


@contextmanager
def use_corpus(name: str):
    """with use_corpus("pandas"): ... every connect() inside talks to the pandas database."""
    if name not in CORPORA:
        raise ValueError(f"unknown corpus {name!r}; choose from {list(CORPORA)}")
    token = current_corpus.set(name)
    try:
        yield
    finally:
        current_corpus.reset(token)


def ensure_database(name: str) -> None:
    """Create the corpus database if it doesn't exist yet (Postgres has no CREATE DATABASE IF NOT EXISTS)."""
    dbname = CORPORA[name].rsplit("/", 1)[1]
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,)).fetchone():
            conn.execute(f'CREATE DATABASE "{dbname}"')

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS doc_versions (
    id             SERIAL PRIMARY KEY,          -- row number, given automatically
    document_id    TEXT NOT NULL,               -- 'employee-handbook' (same for every version)
    title          TEXT NOT NULL,
    version        INT  NOT NULL,
    effective_from DATE NOT NULL,
    source_path    TEXT NOT NULL,
    UNIQUE (document_id, version)               -- the same version can't be added twice
);

CREATE TABLE IF NOT EXISTS chunks (
    id             SERIAL PRIMARY KEY,
    doc_version_id INT  NOT NULL REFERENCES doc_versions(id),  -- which file it came from
    section        TEXT NOT NULL,
    chunk_index    INT  NOT NULL,
    text           TEXT NOT NULL,
    embedding      vector({EMBEDDING_DIM}) NOT NULL              -- the 384 numbers
);

-- An index is like a book's index: it lets the database find close vectors
-- without comparing the question to every single row. HNSW is the method;
-- vector_cosine_ops means "measure closeness by cosine distance (<=>)".
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- ---- Stage 7: the version model ----
-- One row per document (shared by all its versions).
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,                -- 'employee-handbook'
    title       TEXT NOT NULL
);

-- Each version now knows when it STOPPED applying and what state it is in.
--   effective_to : the day the next version took over (NULL = still in force)
--   status       : 'current' | 'superseded' | 'upcoming' (a shortcut; the dates are the truth)
ALTER TABLE doc_versions ADD COLUMN IF NOT EXISTS effective_to DATE;
ALTER TABLE doc_versions ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'current';

-- ---- Stage 12b: keyword search (hybrid retrieval) ----
-- Postgres full-text search: each chunk's words, stemmed ("frequencies" → "frequenc").
-- GENERATED = Postgres keeps it up to date by itself; GIN = an index for "which chunks have word X".
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);

-- ---- Stage 12b: a readable version name ('pandas 2.2'); empty for the handbook ('v3') ----
ALTER TABLE doc_versions ADD COLUMN IF NOT EXISTS label TEXT NOT NULL DEFAULT '';
"""


def connect() -> psycopg.Connection:
    conn = psycopg.connect(CORPORA[current_corpus.get()])
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)          # teach Python how to send/receive vector values
    return conn


def create_tables(reset: bool = False) -> None:
    ensure_database(current_corpus.get())
    with connect() as conn:
        if reset:                  # start from an empty cabinet (useful while learning)
            conn.execute("DROP TABLE IF EXISTS changes, chunks, doc_versions, documents CASCADE")
        conn.execute(SCHEMA)
