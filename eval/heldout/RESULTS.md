# Held-out results (run once, 2026-12-29, system at commit cb8fc7c)

30 questions written from a topic list, never used during development. Shipped setup: version-aware + hybrid search,
llama3.2 (HR) and qwen2.5:7b (pandas). Plain RAG = no version filter, no hybrid, same models.

| | HR: plain RAG | HR: shipped | pandas: plain RAG | pandas: shipped |
|---|---|---|---|---|
| Correct, keyword grader | 7/15 (47%) | 13/15 (87%) | 12/15 (80%) | 12/15 (80%) |
| Correct, read by hand | 7/15 (47%) | **14/15 (93%)** | 12/15 (80%) | **11/15 (73%)** |
| Right section retrieved | 100% | 100% | 38% | 50% |
| Top chunk from right version | 44% | 78% | 25% | 25% |
| Wrong-version chunks ↓ | 47% | **0%** | 30% | **5%** |
| Conflict warnings (2 expected) | - | 1 caught, 1 missed, 1 false alarm | - | - |

## Where hand grading disagrees with the keyword grader (shipped runs)
- **A15** (company party): keyword ✗, by hand ✓. "There is no specific information about company parties" is a refusal the phrase list didn't include.
- **B4** (concat in 2.2): keyword ✓, by hand ✗. It explained `ignore_index`, an old feature, not a 2.2 change.

## Every wrong answer (shipped, by hand)
- **A11** learning budget since 2024: refused. The change log and the documents hold the answer ($1,000 added in v2, $1,500 in v3).
- **B3** pandas 2.1 + PyArrow missing values: the PyArrow guide was not retrieved; answered from 2.1 release notes that don't cover it.
- **B4** concat in 2.2: answered an unrelated feature instead of the 2.2 bug fixes / performance change.
- **B6** unmatched rows after merge: suggested `compare` instead of `merge(indicator=True)`; the right section wasn't retrieved.
- **B11** `limit_area` in ffill, pandas 2.0: talked about `interpolate`'s `limit_area` instead of saying ffill only gained it in 2.2.

## Weaker but counted as correct
- **A3** remote from another city: right ("fully remotely") but hedged, and the conflict with the IT policy was missed.
- **A1**: correct answer, but a false conflict warning.
- **A14**: says there's no mention of hiring, then speculates.
- **B1**: suggests `left_on`/`right_on` (works) and wrongly says the docs have no example; the `on=[...]` section wasn't retrieved.

## What it shows
- **HR: the version-aware design holds up on new questions.** 47% → 93% correct and wrong-version chunks 47% → 0%,
  close to the development set (53% → 100%).
- **pandas: retrieval is the weak spot on new wording.** The right section was found for only 50% of answerable questions
  (95% on the development set), so the shipped system scored about the same as plain RAG (73% vs 80%, one question apart).
  Version filtering still cut wrong-version chunks from 30% to 5%.
- 15 questions per set: one question = ~7%. Treat these as rough numbers.

---

# After adding a reranker (2026-12-29) — no longer unseen

The reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2` over the top 20 hybrid results) was chosen and judged on the
**development** sets only: HR 62/62 kept, best section at #1 89% → 94%; pandas 96% → 98%, at #1 76% → 84%.
The held-out questions were then run once more. These numbers are reported for honesty, not as an unseen score.

| | HR: shipped | HR: + reranker | pandas: shipped | pandas: + reranker |
|---|---|---|---|---|
| Correct, read by hand | 14/15 | 14/15 | 11/15 | **10/15** |
| Right section retrieved | 100% | 100% | 50% | **50%** |
| Best section at #1 | 78% | 89% | 25% | **50%** |
| Wrong-version chunks | 0% | 0% | 5% | 0% |

- **HR:** same score; A15 now refuses cleanly. A11 (learning budget since 2024) still refused.
- **pandas:** the reranker puts the right section first more often **when search found it**, but for B1, B3, B4, B6
  the right section was not among the 20 candidates at all, so there was nothing to move up. B4 and B11 got worse
  (B4 now says nothing changed for concat in 2.2; B11 wrongly says ffill has `limit_area` in 2.0).
- **Lesson:** reranking fixes the *order*, not the *finding*. On new wording the bottleneck is candidate retrieval
  (embedding model / query wording), not ranking.

---

# After switching search embeddings to bge-small-en-v1.5 (2026-12-30) — no longer unseen

Search only (chunks + questions, with bge's query instruction); the contradiction checker stays on MiniLM.
Judged on the development sets first: HR 62/62 (unchanged), pandas 46/48 (MiniLM + reranker: 47/48),
right section found 97% (same), at #1 82% (MiniLM: 84%). Held-out run once:

| | pandas: MiniLM + reranker | pandas: bge-small + reranker |
|---|---|---|
| Correct, read by hand | 10/15 | 10/15 |
| Right section retrieved | 50% | 50% |
| Best section at #1 | 50% | 50% |

- Keyword grader says 11/15 for bge, but **B1** is wrong by hand (talks about MultiIndex levels, not merging on
  several columns); "reset_index" style text matched loosely. B4 copied a `<placeholder>` from the prompt template.
- The same four answerable questions (B1, B3, B4, B6) still don't get their section into the 20 candidates.
  A better embedding model of the same size does not close the wording gap here.
- HR held-out: 14/15 by hand with either model (A11 still refused).
