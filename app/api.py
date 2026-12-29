"""Stage 5: the FastAPI backend, the "front door" of the project.

It turns our Python functions into web addresses ("endpoints") that any program
can call: the /docs test page, the Streamlit chat page (Stage 13), even another app.

Run:  .venv/bin/uvicorn app.api:app --reload
Then open http://localhost:8000/docs
"""
from dataclasses import asdict
from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.changes import get_changes
from app.contradictions import scan
from app.db import CORPORA, connect, use_corpus
from app.ingest import DEFAULT_FILES, ingest
from app.llm import model_name
from app.rag import answer

app = FastAPI(
    title="Version-aware Document Assistant",
    description="Ask questions about versioned documents (an HR handbook, or the pandas docs). "
                "Answers use the version in force on the date you ask about, and cite their sources.",
    version="1.0",
)


# ---- What a request must look like, and what a response looks like ----
# Pydantic models = forms with required fields. FastAPI checks every request
# against them and rejects bad ones with a clear error, before our code runs.

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["How many vacation days do I get?"])
    k: int = Field(5, ge=1, le=20, description="How many chunks to retrieve")
    version_aware: bool = Field(True, description="Only search versions in force on the as-of date")
    as_of: date | None = Field(None, description="Override the as-of date (default: from the question, else today)")
    corpus: Literal["handbook", "pandas"] = Field("handbook", description="Which document collection to ask")
    hybrid: bool = Field(True, description="Meaning + keyword search (Stage 12b); False = meaning only")
    rerank: bool = Field(True, description="A cross-encoder re-orders the top 20 hybrid results (needs hybrid)")


class Source(BaseModel):
    number: int
    title: str
    version: int
    effective_from: str
    effective_to: str | None
    status: str
    label: str = ""               # "pandas 2.2" (empty for the handbook)
    section: str
    distance: float
    cited: bool
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    mode: str                     # "version-aware" or "plain"
    as_of: date | None            # date the search was filtered to (version-aware only)
    as_of_from_question: bool
    sources: list[Source]
    changes: list[dict] = []      # Stage 10: change-log entries, for "what changed?" questions
    conflicts: list[dict] = []    # Stage 11: contradictions between current documents
    corpus: str = "handbook"
    library_version: str | None = None   # Stage 12b: "1.5" when the question said "pandas 1.5"
    model: str = ""                      # which LLM wrote the answer (depends on the collection)


class IngestRequest(BaseModel):
    paths: list[str] = Field(default_factory=lambda: list(DEFAULT_FILES))
    reset: bool = Field(False, description="Empty the database first")


class IngestResponse(BaseModel):
    new_chunks: int
    total_chunks: int


# ---- Endpoints ----

@app.get("/health")
def health():
    """Is the server up, and can it reach each corpus database?"""
    counts = {}
    for name in CORPORA:
        try:
            with use_corpus(name), connect() as conn:
                counts[name] = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        except Exception:                 # database or table not created yet
            counts[name] = 0
    return {"status": "ok", "chunks_in_database": counts["handbook"], "chunks_per_corpus": counts}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Retrieve the closest chunks, then let the LLM answer from them, with citations."""
    with use_corpus(req.corpus):
        a = answer(req.question, k=req.k, plain=not req.version_aware, as_of=req.as_of,
                   hybrid=req.hybrid and req.version_aware,
                   rerank=req.rerank and req.hybrid and req.version_aware)
    return AskResponse(
        question=a.question,
        answer=a.text,
        mode="change log" if a.changes else ("version-aware" if req.version_aware else "plain"),
        as_of=a.as_of,
        as_of_from_question=a.as_of_from_question,
        sources=[
            Source(number=i, title=s.title, version=s.version, effective_from=s.effective_from,
                   effective_to=s.effective_to, status=s.status, label=getattr(s, "label", ""), section=s.section,
                   distance=round(s.distance, 3), cited=i in a.cited, text=s.text)
            for i, s in enumerate(a.sources, 1)
        ],
        changes=[c | {"number": i, "cited": i in a.cited} for i, c in enumerate(a.changes, 1)],
        conflicts=[asdict(c) for c in a.conflicts],
        corpus=req.corpus,
        library_version=getattr(a, "library_version", None),
        model=model_name(req.corpus),
    )


@app.get("/conflicts")
def conflicts():
    """Stage 11: every contradiction between handbook-corpus documents in force today."""
    return [asdict(c) for c in scan()]


@app.get("/changes")
def changes(document_id: str | None = None, to_version: int | None = None,
            corpus: Literal["handbook", "pandas"] = "handbook"):
    """The change log: what each new version changed compared with the one before.
    Default: the latest version of every document."""
    with use_corpus(corpus), connect() as conn:
        return get_changes(conn, document_id, to_version)


@app.post("/ingest", response_model=IngestResponse)
def ingest_documents(req: IngestRequest):
    """Add documents to the database (chunk, embed, store). Already-stored versions are skipped."""
    try:
        new = ingest(req.paths, reset=req.reset)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"File not found: {e.filename}")
    with connect() as conn:
        total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return IngestResponse(new_chunks=new, total_chunks=total)
