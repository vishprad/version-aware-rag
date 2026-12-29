# Version-aware RAG Document Assistant

Ask questions about documents that **change over time** and get answers from the version that
applies to *your* date or *your* library version, with the version named and every fact cited.

**Python · FastAPI · PostgreSQL + pgvector · bge-small embeddings · cross-encoder reranker · Ollama (llama3.2, qwen2.5) · Streamlit · pytest (99 tests)**

- **Tested on unseen questions:** 30 questions written by another model (GPT) from a topic list, never used during development
- **HR policies:** correct answers **33% → 93%** vs plain RAG on those unseen questions; chunks from outdated versions **42% → 0%**
- **Real pandas docs (1.5 → 2.2):** outdated chunks **38% → 0%**, but accuracy stays at plain-RAG level (**67%** vs 73%):
  on new wording the right section is found only half the time. That's the open problem (see Next steps)
- **Contradiction detection:** **92%** precision and recall on labelled sentence pairs

## What it does

- **"How many vacation days do I get?"** → 25 days, *according to the Employee Handbook v3 (effective 2026-03-01)* [1]
- **"How many did I get in 2024?"** → 20 days, from v1, because v1 was in force in 2024
- **"What's the hourly frequency alias in pandas 2.0?"** → `'H'`; in pandas 2.2 → `'h'`
- **"How much is the home office stipend?"** → $750, plus ⚠️ *the IT policy says $500: these current documents disagree*

Plain RAG mixes old and new versions and confidently answers from outdated text. This project
starts from that baseline and adds, one measured step at a time: a version model, date
filtering, attribution, a change log, contradiction detection, hybrid search and reranking.

![Chat page](docs/screenshot.jpg)

## Results

### Held-out test: 30 unseen questions

Written by GPT from a list of topics only (it never saw the documents, the code or the development questions),
then graded with answer keys taken from the documents and read by hand. Plain RAG = no version filter, no hybrid
search, same embeddings and models.

| | HR: plain RAG | HR: this system | pandas: plain RAG | pandas: this system |
|---|---|---|---|---|
| **Correct** (read by hand) | 5/15 (33%) | **14/15 (93%)** | 11/15 (73%) | 10/15 (67%) |
| Chunks from an outdated version ↓ | 42% | **0%** | 38% | **0%** |
| Right section retrieved | 78% | 100% | 62% | 50% |

- **HR:** plain RAG answers 20 vacation days and a $500 stipend (outdated) and can't answer "in July 2025"
  questions; the version filter fixes all of that. The one miss: "what changed in the learning budget since 2024?" was refused.
- **pandas:** no chunk from the wrong version is retrieved any more, but GPT's wording ("rows that don't match after
  a merge") often doesn't reach the right section ("Merge result indicator"), so the model answers from nearby text.
- The first run, before the reranker and embedding change, scored the same on HR (14/15) and 11/15 on pandas.
  Those changes were chosen on the development set. 15 questions per set: one question ≈ 7%.
- Questions, answer keys, the decisions made before the run, and every wrong answer: [`eval/heldout/`](eval/heldout/).

### Development set: the questions the system was built against

These questions were written alongside the system, and settings were tuned on them, so they overstate real-world
accuracy. They show what each feature adds. The current system scores **62/62** (HR) and **46/48** (pandas) here.

**Synthetic HR handbook** (62 questions, 3 versions + a contradicting IT policy). Each column adds one feature;
answers by llama3.2 3B.

| Metric | Plain RAG | + Date filter | + Names the version | + Conflict warnings | + Hybrid search |
|---|---|---|---|---|---|
| Correct (all 62) | 53% | 87% | 98% | 98% | 100% |
| Changed rules | 23% | 86% | 95% | 95% | 100% |
| Removed rules | 0% | 100% | 100% | 100% | 100% |
| As-of accuracy | 0% | 44% | 100% | 100% | 100% |
| Unchanged | 100% | 100% | 100% | 100% | 100% |
| Refuses unknowns | 100% | 100% | 100% | 100% | 100% |
| Current-version % (top-1) | 51% | 89% | 89% | 89% | 89% |
| Wrong-version chunks ↓ | 59% | 0% | 0% | 0% | 0% |
| Names version | 0% | 0% | 100% | 100% | 100% |
| Conflict precision | - | - | - | 100% | 88% |
| Conflict recall | 0% | 0% | 0% | 75% | 88% |

**pandas docs 1.5 → 2.2** (48 questions)

| Metric | Plain RAG | + Version-aware | Final: + hybrid search, qwen2.5 7B |
|---|---|---|---|
| Correct (all 48) | 85% | 94% | **96%** |
| Asked for a version | 82% | 94% | 97% |
| No version → latest | 100% | 100% | 100% |
| Feature not yet released | 100% | 100% | 100% |
| Refuses unknowns | 67% | 67% | 67% |
| Right section retrieved | 84% | 92% | 95% |
| Top chunk from right version | 66% | 76% | 76% |
| Wrong-version chunks ↓ | 15% | 0% | 0% |
| Names version | 58% | 95% | 95% |

The first two columns use llama3.2 3B with the first pandas prompt, so they isolate the effect of version-aware
retrieval. The last column adds hybrid search, qwen2.5 7B and the final prompt (MiniLM embeddings, before the reranker).

### Contradiction detector alone
On 30 hand-labelled sentence pairs: **precision 92%, recall 92%** (`eval/contradiction_eval.py`).
The full corpus scan finds exactly the 2 planted conflicts. On the held-out HR questions it caught 1 of the 2
expected conflicts and raised 1 false alarm.

<details>
<summary><b>Detailed results:</b> retrieval experiments, model comparison, first pandas prompt</summary>

### Retrieval experiments: reranker and embedding model (pandas)

Decisions were made on the development set; the held-out set was run once more afterwards, for honesty.

| pandas | Hybrid (MiniLM) | + Reranker (MiniLM) | + Reranker (bge-small) |
|---|---|---|---|
| Development set: correct (48) | 46 (96%) | 47 (98%) | 46 (96%) |
| Development set: right section at #1 | 76% | 84% | 82% |
| Held-out: correct, read by hand (15) | 11 | 10 | 10 |
| Held-out: right section found | 50% | 50% | 50% |
| Held-out: right section at #1 | 25% | 50% | 50% |

The reranker moves the right section to the top when search finds it, but on the held-out wording search
often doesn't find it at all, and a better embedding model of the same size didn't change that. On HR, all
three settings score 62/62 (development) and 14/15 (held-out).

### Does a bigger local model fix the hybrid slips? (pandas, 48 questions)

Same retrieval and prompt, only the answering model changes (both run locally in Ollama).

| Metric | llama3.2 3B | llama3.2 3B + hybrid | qwen2.5 7B | qwen2.5 7B + hybrid |
|---|---|---|---|---|
| Correct (all 48) | 90% | 92% | 90% | 96% |
| Asked for a version | 94% | 97% | 88% | 97% |
| No version → latest | 100% | 100% | 100% | 100% |
| Feature not yet released | 71% | 71% | 100% | 100% |
| Refuses unknowns | 67% | 67% | 67% | 67% |
| Right section retrieved | 92% | 95% | 92% | 95% |
| Top chunk from right version | 76% | 76% | 76% | 76% |
| Wrong-version chunks ↓ | 0% | 0% | 0% | 0% |
| Names version | 92% | 89% | 89% | 95% |

With qwen2.5 7B, hybrid search goes from 90% to **96%**: the extra keyword-found chunks help a stronger
model instead of confusing it. Each question is about 2%, so differences of one or two questions are noise.
qwen is about 2× slower (14 s vs 7 s per question on this Mac). These runs use the final pandas prompt (a fill-in answer template).

### Same test on the HR handbook (62 questions)

| Metric | llama3.2 3B | llama3.2 3B + hybrid | qwen2.5 7B | qwen2.5 7B + hybrid |
|---|---|---|---|---|
| Correct (all 62) | 98% | 100% | 98% | 100% |
| Changed rules | 95% | 100% | 95% | 100% |
| Removed rules | 100% | 100% | 100% | 100% |
| As-of accuracy | 100% | 100% | 100% | 100% |
| Unchanged | 100% | 100% | 100% | 100% |
| Refuses unknowns | 100% | 100% | 100% | 100% |
| Current-version % (top-1) | 89% | 89% | 89% | 89% |
| Wrong-version chunks ↓ | 0% | 0% | 0% | 0% |
| Names version | 100% | 100% | 98% | 100% |
| Conflict precision | 100% | 88% | 100% | 88% |
| Conflict recall | 75% | 88% | 75% | 88% |

On clean, short policy documents the two models score the same: the only miss without hybrid (c09) is a
*retrieval* miss, which hybrid search fixes for both. Conflict warnings come from the NLI model, not the
answering model, so they are identical too. The bigger model only pays off on messier real docs (pandas).
llama3.2 answers in about 3 s per question, qwen2.5 in 6–9 s.

### pandas with the first prompt (llama3.2 3B)

| Metric | Plain RAG | Version-aware | Version-aware + hybrid |
|---|---|---|---|
| Correct (all 48) | 85% | 94% | 92% |
| Asked for a version | 82% | 94% | 94% |
| No version → latest | 100% | 100% | 100% |
| Feature not yet released | 100% | 100% | 86% |
| Refuses unknowns | 67% | 67% | 67% |
| Right section retrieved | 84% | 92% | 95% |
| Top chunk from right version | 66% | 76% | 76% |
| Wrong-version chunks ↓ | 15% | 0% | 0% |
| Names version | 58% | 95% | 92% |

With this prompt, hybrid search found the right section more often but llama3.2 answered one question fewer
correctly. A clearer prompt and a stronger model turned the same retrieval into the 96% above.

</details>

Every run is in `results/` and re-graded by `python -m eval.compare`.

## How it works

```mermaid
flowchart LR
    U[Streamlit chat] -->|POST /ask| API[FastAPI]
    API --> R{Router}
    R -->|"what changed?"| CL[(Change log)]
    R -->|question| D[As-of date<br/>'in 2024' · 'pandas 1.5' · today]
    D --> S[Hybrid search<br/>meaning + keywords<br/>only versions in force on that date]
    S --> PG[(Postgres + pgvector)]
    S --> RR[Reranker<br/>cross-encoder picks best 5 of 20]
    RR --> C[Contradiction check<br/>NLI cross-encoder]
    C --> L[LLM: answer, name the version,<br/>cite sources]
    CL --> L
    L --> API
```

| Part | What it does | File |
|---|---|---|
| Chunking | One section per chunk, long sections cut at sentence boundaries with overlap | `app/chunking.py` |
| Embeddings | `bge-small-en-v1.5` for search; `all-MiniLM-L6-v2` for the contradiction checker (both local, 384 dims) | `app/embed.py` |
| Version model | `documents` + `doc_versions(effective_from, effective_to, status)`; a new version supersedes, nothing is deleted | `app/db.py`, `app/versions.py` |
| As-of date | Reads "in 2024", "March 2025", "pandas 1.5" from the question; default today | `app/dates.py`, `app/pandas_docs.py` |
| Retrieval | pgvector HNSW + `iterative_scan`, Postgres full-text, merged with Reciprocal Rank Fusion, then a cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) | `app/retrieve.py`, `app/rerank.py` |
| Answering | Refuse-first prompt, version attribution, `[n]` citations; one Ollama model per collection (or Claude) | `app/rag.py`, `app/llm.py` |
| Change log | Section-by-section diffs between consecutive versions | `app/changes.py` |
| Contradictions | `cross-encoder/nli-deberta-v3-base` across *different* current documents | `app/contradictions.py` |
| API / UI | FastAPI (`/ask`, `/changes`, `/conflicts`, `/ingest`, `/health`), Streamlit chat | `app/api.py`, `ui/chat.py` |

## Key engineering decisions

- **Filter by version inside the vector search.** The as-of condition runs in the same pgvector query, with
  `hnsw.iterative_scan` so a strict filter still returns a full set of *k* chunks. Old versions are kept, never deleted.
- **Hybrid search with Reciprocal Rank Fusion.** Meaning search misses exact names like `'h'` or `case_when`;
  Postgres full-text catches them. Each method's top hit is always kept, because RRF alone dropped a keyword-only #1.
- **A held-out test before any claim.** The development scores (100% / 96%) were fitted to questions written
  alongside the system, so 30 unseen questions from another model were frozen, graded from the documents and run once.
  They confirmed the version filter (HR 33% → 93%) and exposed a retrieval gap on pandas.
- **Reranker kept on development evidence.** It lifted the best section to #1 more often (pandas 76% → 84%) and fixes the
  *order* of what search finds, but not what search misses. A better embedding model (bge-small) scored the same as
  MiniLM; bge-small, built for search, is kept. The contradiction checker stays on MiniLM, because its thresholds were
  measured on MiniLM's similarity scale.
- **NLI scored in both directions and averaged.** Taking the higher direction gave 75% precision (false alarms);
  taking the lower missed a real conflict; the average reached 92% / 92%.
- **Safety text written by code, not the LLM.** The contradiction warning and the copied-"..." cleanup are added
  after generation, so the model can't skip or invent them.
- **A model per collection, chosen by evaluation.** llama3.2 3B ties qwen2.5 7B on short policies at 2–3× the speed;
  qwen2.5 wins on long technical docs (96% vs 92%), so each collection gets its own.
- **Prompts tested per model.** An example ending in "..." was copied by qwen; a concrete example sentence was copied
  word for word by llama3.2 (44%). A fill-in template fixed pandas but hurt the handbook, so each keeps what measured best.

## Run it

Needs Python 3.11+ (exact versions tested on 3.13), [Docker Desktop](https://www.docker.com/products/docker-desktop/) **running**, and [Ollama](https://ollama.com).

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-lock.txt   # exact tested versions
# (or requirements.txt for the latest versions of the same packages)
cp .env.example .env
docker compose up -d                        # Postgres 17 + pgvector
ollama pull llama3.2                        # answers HR handbook questions
ollama pull qwen2.5:7b                      # answers pandas questions (4.7 GB)
.venv/bin/python -m app.ingest --reset      # handbook corpus (43 chunks)
.venv/bin/python -m app.pandas_docs         # pandas corpus (fetches from GitHub, ~1,250 chunks)
.venv/bin/uvicorn app.api:app --port 8000   # API, try http://localhost:8000/docs
.venv/bin/streamlit run ui/chat.py          # chat page, http://localhost:8501
```

**One model per collection** (set in `.env`): `OLLAMA_MODEL_HANDBOOK=llama3.2` (short, clean policies:
same accuracy, 2–3× faster) and `OLLAMA_MODEL_PANDAS=qwen2.5:7b` (long technical docs: 96% vs 92%).
`OLLAMA_MODEL=...` overrides both, for experiments. `/ask` responses include the `model` that answered.
To use Claude instead of Ollama, set `LLM_PROVIDER=claude` and `ANTHROPIC_API_KEY` in `.env`.

Evaluate and test:

```bash
.venv/bin/python -m eval.run_eval --name final --hybrid --rerank        # 62 handbook questions
.venv/bin/python -m eval.run_eval --corpus pandas --name pandas_final --hybrid --rerank   # 48 pandas questions
.venv/bin/python -m eval.run_eval --name heldout_hr --hybrid --rerank --questions eval/heldout/hr_questions.jsonl
.venv/bin/python -m eval.contradiction_eval                             # NLI precision / recall
.venv/bin/python -m eval.compare                                        # results/summary.md
.venv/bin/pytest -q
```

## Next steps

- **Close the pandas retrieval gap.** On unseen wording the right section is found only half the time. Query rewriting
  (the LLM first turns the question into documentation-style terms, e.g. "merge indicator, left_only") or a larger
  embedding model would target this directly. Judge on the development set, then a *new* held-out set.
- **More held-out questions, written by people.** 15 per set is small (one question ≈ 7%), and GPT's questions are
  cleaner than real users'.
- **Refuse when nothing matches.** Out-of-scope refusals on the pandas development set are the weakest score (67%).
  A minimum-relevance check before answering, enforced in code, would catch most of these.
- **Check claims about removed features.** Build a "removed / deprecated in version X" list from the release
  notes and flag answers that contradict it (qwen2.5 once claimed `DataFrame.append` still works in 2.2).
- **Compare two versions.** Support "what's different between pandas 1.5 and 2.2?" (today a question maps to one as-of date).

## Credits

pandas documentation © the pandas development team, BSD 3-Clause (see `data/pandas/NOTICE.md`).
