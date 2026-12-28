# Version-aware RAG Document Assistant

Ask questions about documents that **change over time** and get answers from the version that
applies to *your* date or *your* library version, with the version named and every fact cited.

- **"How many vacation days do I get?"** → 25 days, *according to the Employee Handbook v3 (effective 2026-03-01)* [1]
- **"How many did I get in 2024?"** → 20 days, from v1, because v1 was in force in 2024
- **"What's the hourly frequency alias in pandas 2.0?"** → `'H'`; in pandas 2.2 → `'h'`
- **"How much is the home office stipend?"** → $750, plus ⚠️ *the IT policy says $500: these current documents disagree*

Plain RAG mixes old and new versions and confidently answers from outdated text. This project
starts from that baseline and adds, one measured step at a time: a version model, date
filtering, attribution, a change log, contradiction detection and hybrid search.

![Chat page](docs/screenshot.jpg)

## Results

### Synthetic HR handbook (62 questions, 3 versions + a contradicting IT policy)

Each column adds one feature on top of the column before it.

| Metric | Plain RAG | + Date filter | + Names the version | + Conflict warnings | + Hybrid search (final) |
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

### Real corpus: pandas docs 1.5 → 2.2 (48 questions)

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
qwen is about 2× slower (14 s vs 7 s per question on this Mac). The pandas prompt changed for this
comparison (see Limitations), so these numbers are not directly comparable with the table above.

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

### Contradiction detector alone
On 30 hand-labelled sentence pairs: **precision 92%, recall 92%** (`eval/contradiction_eval.py`).
The full corpus scan finds exactly the 2 planted conflicts.

**Headline:** version-aware retrieval removes outdated chunks completely (59% → **0%** on the handbook,
15% → **0%** on pandas) and lifts accuracy from 53% to **100%** on the handbook and from 85% to **94%** on real pandas docs.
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
    S --> C[Contradiction check<br/>NLI cross-encoder]
    C --> L[LLM: answer, name the version,<br/>cite sources]
    CL --> L
    L --> API
```

| Part | What it does | File |
|---|---|---|
| Chunking | One section per chunk, long sections cut at sentence boundaries with overlap | `app/chunking.py` |
| Embeddings | `all-MiniLM-L6-v2` (local, 384 dims) | `app/embed.py` |
| Version model | `documents` + `doc_versions(effective_from, effective_to, status)`; a new version supersedes, nothing is deleted | `app/db.py`, `app/versions.py` |
| As-of date | Reads "in 2024", "March 2025", "pandas 1.5" from the question; default today | `app/dates.py`, `app/pandas_docs.py` |
| Retrieval | pgvector HNSW + `iterative_scan`, Postgres full-text, merged with Reciprocal Rank Fusion | `app/retrieve.py` |
| Answering | Refuse-first prompt, version attribution, `[n]` citations; one Ollama model per collection (or Claude) | `app/rag.py`, `app/llm.py` |
| Change log | Section-by-section diffs between consecutive versions | `app/changes.py` |
| Contradictions | `cross-encoder/nli-deberta-v3-base` across *different* current documents | `app/contradictions.py` |
| API / UI | FastAPI (`/ask`, `/changes`, `/conflicts`, `/ingest`, `/health`), Streamlit chat | `app/api.py`, `ui/chat.py` |

## Run it

Needs Python 3.11+, Docker, and [Ollama](https://ollama.com).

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
.venv/bin/python -m eval.run_eval --name final --hybrid                 # 62 handbook questions
.venv/bin/python -m eval.run_eval --corpus pandas --name pandas_hybrid --hybrid   # 48 pandas questions
.venv/bin/python -m eval.contradiction_eval                             # NLI precision / recall
.venv/bin/python -m eval.compare                                        # results/summary.md
.venv/bin/pytest -q
```

## Limitations

- **Small, self-made test sets.** 62 synthetic and 48 pandas questions, written by us. Several thresholds (NLI 0.8, relevance 0.40, the "keep each method's top pick" rule) were chosen while looking at these same sets, so expect lower numbers on new data.
- **Keyword grading.** Answers are graded by expected/forbidden words, which can be fooled. Two grading rules were loosened after seeing results (and are documented): conflict answers may mention the other document's value, and "no mention" counts as a refusal. The LLM judge (llama3.2) disagreed with correct answers too often to be the main score.
- **Small local models.** llama3.2 (3B) sometimes misreads tables or copies source labels into the answer. With the first pandas prompt, hybrid search found the right section more often but answered one fewer question right. With qwen2.5 7B (`OLLAMA_MODEL=qwen2.5:7b`), hybrid reaches 96%. Both models still make content mistakes (e.g. qwen claims `DataFrame.append` still works in 2.2).
- **Prompts are model-specific.** An example answer ending in "..." was copied literally by qwen; a concrete example sentence was copied word for word by llama3.2 (accuracy fell to 44%). A placeholder template (`<the answer>`) worked for both on pandas, but on the HR handbook it made llama3.2 copy the source label and drop citations (93% → 82%), so the HR prompt keeps its example and a small code cleanup removes the rare copied "..." (1 answer in 62).
- **Contradictions:** one false alarm in the hybrid run (working hours vs on-site days), and one missed conflict (c07). Detection only compares chunks retrieved together, and only between *different* documents in the handbook corpus, because pandas release notes are *meant* to differ.
- **Versions from dates only.** A question gets one as-of date. "Compare 1.5 and 2.2" isn't supported (except the handbook's "what changed?" change log).
- **pandas subset:** 5 user-guide pages + 4 release notes, not the whole documentation. Questions outside them are (correctly) refused.
- **Not deployed;** runs locally with Docker + Ollama.

## Next steps

- **Test on unseen questions.** The scores above come from questions written alongside the system, with
  settings tuned on them. A fresh, held-out set (ideally written by someone else) would give a trustworthy number.
- **Refuse when nothing matches.** On pandas, refusing out-of-scope questions is the weakest score (67%):
  asked about BigQuery, both models answered from loosely related pages. A minimum-relevance check before
  answering, enforced in code, would fix most of these.
- **Rerank.** The right section is almost always retrieved, but it's the top result only 76–91% of the time.
  A cross-encoder reranker over the top 20 candidates should lift that.
- **Check claims about removed features.** Build a "removed / deprecated in version X" list from the release
  notes and flag answers that contradict it (qwen2.5 once claimed `DataFrame.append` still works in 2.2).
- **Compare two versions.** Support "what's different between pandas 1.5 and 2.2?" (today a question maps to one as-of date).
- **Contradictions beyond retrieved chunks.** Run the corpus-wide scan at ingest time and store the conflicts,
  instead of only comparing the chunks retrieved for one question.

## Credits

pandas documentation © the pandas development team, BSD 3-Clause (see `data/pandas/NOTICE.md`).
