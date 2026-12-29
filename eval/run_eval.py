"""Stage 6: automatic evaluation (the "exam" for our assistant).

For every question in eval/questions.jsonl:
  1. run the full RAG pipeline
  2. score RETRIEVAL: did we find the right section from the right version?
  3. score the ANSWER two ways:
       - keyword check: must contain an expected fact, must not contain an outdated one
       - LLM judge (optional, --judge): another LLM call compares it with the reference
  4. write one row per question to results/<name>.csv and print a summary

Run:  .venv/bin/python -m eval.run_eval --name baseline --plain --judge     (plain RAG)
      .venv/bin/python -m eval.run_eval --name version_aware --judge        (Stage 8+)
"""
import argparse
import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from app.db import use_corpus
from app.llm import generate
from app.rag import NOT_FOUND, answer

QUESTIONS = Path("eval/questions.jsonl")
RESULTS = Path("results")


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def contains(text: str, term: str, case_sensitive: bool = False) -> bool:
    """Whole-term match. '20' must not match inside '2024'.
    case_sensitive (Stage 12b): pandas' hourly alias is 'H' in 2.0 but 'h' in 2.2."""
    if case_sensitive:
        return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text) is not None
    return re.search(r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)", text.lower()) is not None


def keyword_correct(q: dict, answer_text: str) -> bool:
    text = re.sub(r"\[\d+\]", "", answer_text)          # remove [1] citations first
    cs = q.get("case_sensitive", False)
    has_expected = not q["expect_any"] or any(contains(text, t, cs) for t in q["expect_any"])
    has_forbidden = any(contains(text, t, cs) for t in q["expect_none"])
    return has_expected and not has_forbidden


WARNING_MARK = "\n\n⚠️"


def graded_text(q: dict, text: str) -> tuple[str, bool]:
    """Stage 11: grade the assistant's own answer, not the ⚠️ block (it quotes the other document
    on purpose). Returns (text to grade, whether forbidden terms should be ignored).
    When a conflict is expected AND the answer flags it, mentioning the other document's value
    ("IT policy says 3 days on-site") is correct behaviour, so expect_none is not applied."""
    flagged = WARNING_MARK in text
    return text.split(WARNING_MARK)[0], bool(q.get("conflict") and flagged)


def grade(q: dict, text: str) -> bool:
    own, ignore_forbidden = graded_text(q, text)
    if ignore_forbidden:
        return not q["expect_any"] or any(contains(own, t, q.get("case_sensitive", False)) for t in q["expect_any"])
    return keyword_correct(q, own)


def conflict_scores(rows: list[dict]) -> tuple[float, float, int, int, int]:
    """Precision / recall of the ⚠️ warning against the questions' 'conflict' labels."""
    lab = [r for r in rows if r.get("conflict_expected") in (0, 1, "0", "1")]
    tp = sum(int(r["conflict_expected"]) and int(r["conflict_flagged"]) for r in lab)
    fp = sum((not int(r["conflict_expected"])) and int(r["conflict_flagged"]) for r in lab)
    fn = sum(int(r["conflict_expected"]) and not int(r["conflict_flagged"]) for r in lab)
    return (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0), tp, fp, fn


def retrieval_scores(q: dict, sources) -> dict:
    """Hit = the expected section from the expected version is among the retrieved chunks."""
    if q["section"] == "-":                              # removed / not-in-docs: nothing to find
        return {"retrieval_hit": "", "top1_right_version": "", "wrong_version_share": ""}

    def is_target(s):
        return (s.document_id == q["doc"] and s.version == q["version"]
                and q["section"].lower() in s.section.lower())

    same_doc = [s for s in sources if s.document_id == q["doc"]]
    wrong = [s for s in same_doc if s.version != q["version"]]
    return {
        "retrieval_hit": int(any(is_target(s) for s in sources)),
        "top1_right_version": int(is_target(sources[0])),
        # share of retrieved chunks that came from an outdated/other version of the same document
        "wrong_version_share": round(len(wrong) / len(sources), 2),
    }


def attributed(q: dict, answer_text: str) -> int | str:
    """Stage 9: does the answer name the version it should be using? ('v3' / 'version 3')"""
    if q.get("label"):                                   # Stage 12b pandas: "pandas 2.0" / "2.0.0"
        return int(contains(answer_text, q["label"]))
    if q["category"] in {"not_in_docs", "removed"} or q["doc"] != "employee-handbook":
        return ""
    v = q["version"]
    return int(contains(answer_text, f"v{v}") or contains(answer_text, f"version {v}"))


JUDGE_SYSTEM = """You grade answers. Compare the ASSISTANT ANSWER with the REFERENCE ANSWER.
Reply with exactly one word: CORRECT if the assistant answer states the same key facts as the
reference and contradicts nothing in it, otherwise INCORRECT."""


def judge(q: dict, answer_text: str) -> int:
    verdict = generate(JUDGE_SYSTEM, f"QUESTION: {q['question']}\nREFERENCE ANSWER: {q['reference']}\n"
                                     f"ASSISTANT ANSWER: {answer_text}", max_tokens=5)
    return int(verdict.strip().upper().startswith("CORRECT"))


def run(name: str, use_judge: bool, limit: int | None = None, plain: bool = False,
        corpus: str = "handbook", questions_path: Path = QUESTIONS, hybrid: bool = False,
        rerank: bool = False) -> Path:
    with use_corpus(corpus):
        return _run(name, use_judge, limit, plain, questions_path, hybrid, rerank)


def _run(name, use_judge, limit, plain, questions_path, hybrid=False, rerank=False) -> Path:
    questions = load_questions(questions_path)[:limit]
    rows = []
    for i, q in enumerate(questions, 1):
        t0 = time.perf_counter()
        a = answer(q["question"], plain=plain, hybrid=hybrid, rerank=rerank)
        seconds = round(time.perf_counter() - t0, 2)
        row = {
            "id": q["id"], "category": q["category"], "question": q["question"],
            "reference": q["reference"], "answer": a.text,
            **retrieval_scores(q, a.sources),
            "keyword_correct": int(grade(q, a.text)),
            "attributed": attributed(q, a.text),
            "conflict_expected": "" if q.get("conflict") is None else int(q["conflict"]),
            "conflict_flagged": int(bool(getattr(a, "conflicts", []))),
            "judge_correct": judge(q, graded_text(q, a.text)[0]) if use_judge else "",
            "cited": int(bool(a.cited)) if q["category"] != "not_in_docs" else "",
            "refused": int(NOT_FOUND.lower()[:20] in a.text.lower()),
            "retrieved": " | ".join(f"v{s.version} {s.section}" for s in a.sources),
            "seconds": seconds,
        }
        rows.append(row)
        mark = "✓" if row["keyword_correct"] else "✗"
        print(f"[{i:>2}/{len(questions)}] {mark} {q['id']} {q['question'][:60]}")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{name}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print_summary(rows, use_judge)
    print(f"\nPer-question results: {out}")
    return out


def pct(values) -> str:
    vals = [v for v in values if v != ""]
    return f"{100 * sum(vals) / len(vals):.0f}%" if vals else "-"


def print_summary(rows: list[dict], use_judge: bool) -> None:
    groups = defaultdict(list)
    for r in rows:
        groups[r["category"]].append(r)
    groups["ALL"] = rows
    header = f"\n{'category':<12} {'n':>3} {'correct':>8} {'judge':>6} {'ret.hit':>8} {'top1 ok':>8} {'old-ver':>8} {'cited':>6} {'attrib':>7}"
    print(header + "\n" + "-" * (len(header) - 1))
    for cat in ["changed", "removed", "as_of", "unchanged", "version", "latest", "not_yet", "not_in_docs", "ALL"]:
        g = groups.get(cat, [])
        if not g:
            continue
        old = [r["wrong_version_share"] for r in g if r["wrong_version_share"] != ""]
        print(f"{cat:<12} {len(g):>3} {pct(r['keyword_correct'] for r in g):>8} "
              f"{pct(r['judge_correct'] for r in g) if use_judge else '-':>6} "
              f"{pct(r['retrieval_hit'] for r in g):>8} {pct(r['top1_right_version'] for r in g):>8} "
              f"{(f'{100 * sum(old) / len(old):.0f}%' if old else '-'):>8} {pct(r['cited'] for r in g):>6} "
              f"{pct(r['attributed'] for r in g):>7}")
    p, r_, tp, fp, fn = conflict_scores(rows)
    print(f"\nConflict warnings: precision {p:.0%}  recall {r_:.0%}  (caught {tp}, false alarms {fp}, missed {fn})")
    if use_judge:
        agree = sum(r["judge_correct"] == r["keyword_correct"] for r in rows)
        print(f"\nJudge agrees with keyword check on {agree}/{len(rows)} questions.")
    print(f"Average time per question: {sum(r['seconds'] for r in rows) / len(rows):.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="baseline")
    p.add_argument("--judge", action="store_true", help="also grade with an LLM judge")
    p.add_argument("--limit", type=int, help="only the first N questions (quick try)")
    p.add_argument("--plain", action="store_true", help="baseline: search all versions (Stages 3-6)")
    p.add_argument("--corpus", default="handbook", choices=["handbook", "pandas"])
    p.add_argument("--hybrid", action="store_true", help="Stage 12b: meaning + keyword search")
    p.add_argument("--rerank", action="store_true", help="cross-encoder reranks the top 20 (needs --hybrid)")
    p.add_argument("--questions", help="question file (default: the development set of the corpus)")
    args = p.parse_args()
    qpath = Path(args.questions) if args.questions else (
        Path("eval/pandas_questions.jsonl") if args.corpus == "pandas" else QUESTIONS)
    run(args.name, args.judge, args.limit, args.plain, args.corpus, qpath, args.hybrid, args.rerank)
