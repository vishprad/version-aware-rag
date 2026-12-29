# Held-out test questions

These questions are **unseen**: the system was never built or tuned on them. They give the honest score.

## Rules (please read before writing)

1. **Don't open the documents** (`data/`) or the existing test questions (`eval/*.jsonl`) while writing.
   Ask the way a real employee or a real pandas user would, in your own words.
2. **Don't write answers.** Just questions. Claude adds the expected answers afterwards, from the documents.
3. **Mix the kinds** (rough targets below). Typos and casual wording are welcome: real users write like that.
4. Once you've written them, **nothing in the system changes** before the run. The run happens once, and its
   score is reported as it is, even if it's worse than the development set.
   System frozen at commit `cb8fc7c` (only the README changed after it).

---

## Part A: Kestrel HR handbook (aim for 12–15 questions)

**What the documents cover:** a company handbook in 3 versions — v1 (in force from 2024-01-01),
v2 (from 2025-04-01) and v3 (from 2026-03-01, current) — plus a separate IT and Security Policy (from 2025-06-01).
Topics: working hours, probation, vacation, sick leave, parental leave, remote work, equipment / home office,
gym reimbursement (older versions), expenses, learning budget, code of conduct, leaving the company;
IT: laptops, passwords, network access and office work, home office equipment, data handling.

Kinds of question to include (the examples only show the kind: write your own, don't reuse them):
- **Today** (about 5): normal questions about the current rules. "how much vacation do I get"
- **In the past** (about 4): name a date or year. "what was the sick leave policy in 2024?"
- **What changed** (1–2): "what changed in the latest handbook?"
- **Not covered** (2–3): things a handbook like this might *not* contain. "is there a company car?"

| #  | Question | Kind (today / past / changed / not covered) |
|----|----------|------|
| A1 |  |  |
| A2 |  |  |
| A3 |  |  |
| A4 |  |  |
| A5 |  |  |
| A6 |  |  |
| A7 |  |  |
| A8 |  |  |
| A9 |  |  |
| A10 |  |  |
| A11 |  |  |
| A12 |  |  |
| A13 |  |  |
| A14 |  |  |
| A15 |  |  |

---

## Part B: pandas docs (aim for 12–15 questions)

**What the documents cover:** pandas versions **1.5, 2.0, 2.1 and 2.2**, but only these parts:
the user-guide pages on **merging / joining / concat**, **copy-on-write**, **PyArrow-backed data**,
**missing data (NaN, NA)** and **time series / dates**, plus the **release notes ("What's new")** of
1.5.0, 2.0.0, 2.1.0 and 2.2.0. Anything else in pandas (plotting, I/O formats, groupby…) is *not* included.

Kinds of question to include (the examples only show the kind: write your own, don't reuse them):
- **For a version** (about 6): name a version. "in pandas 1.5 how do I append two dataframes?"
- **No version** (about 2): the system should answer for the latest (2.2). "what does copy on write do?"
- **Not yet released** (2–3): ask about something in an older version that you think came later.
  "can I use X in pandas 2.0?" (Don't worry if you guess wrong; Claude checks it.)
- **Not covered** (2–3): pandas topics outside the pages above, or not about pandas at all.

| #  | Question | Kind (version / no version / not yet / not covered) |
|----|----------|------|
| B1 |  |  |
| B2 |  |  |
| B3 |  |  |
| B4 |  |  |
| B5 |  |  |
| B6 |  |  |
| B7 |  |  |
| B8 |  |  |
| B9 |  |  |
| B10 |  |  |
| B11 |  |  |
| B12 |  |  |
| B13 |  |  |
| B14 |  |  |
| B15 |  |  |

---

When you're done, save the file and tell Claude "questions are ready".
