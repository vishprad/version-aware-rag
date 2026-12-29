# Held-out set: decisions made BEFORE the run

Source: 30 questions written from a topic list only (`questions_raw.md`, verbatim).
System frozen at commit `cb8fc7c`. Each set is run once. No code, prompt or setting changes after seeing results.

**Dropped:** none. All 30 questions are gradeable from the documents.

**Answer keys** were written from the documents (`hr_questions.jsonl`, `pandas_questions.jsonl`). Changes to the question writer's own labels:
- **B12 (pivot table) and B13 (pie chart):** labelled out of scope by the question writer, but the included release notes do mention
  `pivot_table` and plotting (bug fixes only, no how-to). Graded as correct if the assistant refuses **or** names the
  right function (`pivot_table`, `.plot.pie`).
- **A3 and A4:** the current handbook and the IT policy disagree (remote work; $750 vs $500 stipend), so a conflict warning
  is expected. A2 and A5–A15 expect no warning.
- **A10, A11 ("what changed"):** retrieval is not scored (the change log answers these).

**Refusal phrases** for "not covered" / "not yet" questions: the same list as the pandas development set
("couldn't find", "not available", "no mention", "does not exist", "not yet", …). For "not yet" questions, naming the
version that added the feature ("2.0", "2.2") or answering "No," also counts.

**Setup as shipped:** version-aware + hybrid search; llama3.2 answers HR, qwen2.5:7b answers pandas.
A plain-RAG run (no version filter, no hybrid, same models) is also run once, for comparison.

**Grading** is the same keyword grader as the development set. Every answer is also read by hand and any
disagreement with the keyword grade is reported, not silently changed.
