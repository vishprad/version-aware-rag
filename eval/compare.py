"""Stage 12: one table comparing every saved run, all re-graded with today's grader.

  current-version %  = questions about today's rules whose TOP chunk is from the right version
  as-of accuracy     = correct answers to "what was the rule in 2024?" questions
  wrong-version share = share of retrieved chunks that came from another version of the document
  conflict P / R     = precision / recall of the ⚠️ warning vs the questions' 'conflict' labels

Run:  .venv/bin/python -m eval.compare  [--prefix handbook]  → prints + writes results/summary.md
"""
import csv
import sys
from pathlib import Path

from eval.run_eval import RESULTS, attributed, conflict_scores, grade, load_questions

RUNS = [("baseline", "Plain RAG"), ("version_aware", "+ Date filter"),
        ("attributed", "+ Names the version"), ("final", "+ Conflict warnings"),
        ("final_hybrid", "+ Hybrid search (final)")]
PANDAS_RUNS = [("pandas_baseline", "Plain RAG"), ("pandas_version_aware", "Version-aware"),
               ("pandas_hybrid", "Version-aware + hybrid")]
PANDAS_QUESTIONS = Path("eval/pandas_questions.jsonl")
HANDBOOK_MODEL_RUNS = [("final", "llama3.2 3B"), ("final_hybrid", "llama3.2 3B + hybrid"),
                       ("handbook_qwen", "qwen2.5 7B"), ("handbook_qwen_hybrid", "qwen2.5 7B + hybrid")]
# Same retrieval, same prompt (the placeholder answer format), only the answering model changes.
MODEL_RUNS = [("pandas_llama_v2_version_aware", "llama3.2 3B"), ("pandas_llama_v2_hybrid", "llama3.2 3B + hybrid"),
              ("pandas_qwen_version_aware", "qwen2.5 7B"), ("pandas_qwen_hybrid", "qwen2.5 7B + hybrid")]


def pct(vals) -> str:
    vals = [float(v) for v in vals if v not in ("", None)]
    return f"{100 * sum(vals) / len(vals):.0f}%" if vals else "-"


def summarise(name: str, questions: Path | None = None) -> dict | None:
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        return None
    qs = {q["id"]: q for q in (load_questions(questions) if questions else load_questions())}
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        q = qs[r["id"]]
        r["keyword_correct"] = int(grade(q, r["answer"]))          # re-grade with today's rules
        r["attributed"] = attributed(q, r["answer"])
        r["conflict_expected"] = "" if q.get("conflict") is None else int(q["conflict"])
        r["conflict_flagged"] = int(r.get("conflict_flagged") or 0)
    by = lambda *cats: [r for r in rows if r["category"] in cats]
    p, rec, *_ = conflict_scores(rows)
    return {
        "overall": pct(r["keyword_correct"] for r in rows),
        "changed": pct(r["keyword_correct"] for r in by("changed")),
        "removed": pct(r["keyword_correct"] for r in by("removed")),
        "as_of": pct(r["keyword_correct"] for r in by("as_of")),
        "unchanged": pct(r["keyword_correct"] for r in by("unchanged")),
        "not_in_docs": pct(r["keyword_correct"] for r in by("not_in_docs")),
        "current_version": pct(r["top1_right_version"] for r in by("changed", "unchanged")),
        "wrong_version": pct(r["wrong_version_share"] for r in rows),
        "attributed": pct(r["attributed"] for r in rows),
        "conflict_p": f"{p:.0%}" if p or rec else "-",
        "conflict_r": f"{rec:.0%}",
        "version": pct(r["keyword_correct"] for r in by("version")),
        "latest": pct(r["keyword_correct"] for r in by("latest")),
        "not_yet": pct(r["keyword_correct"] for r in by("not_yet")),
        "retrieval_hit": pct(r["retrieval_hit"] for r in rows),
        "top1": pct(r["top1_right_version"] for r in by("version", "latest")),
    }


COLUMNS = [("overall", "Correct (all 62)"), ("changed", "Changed rules"), ("removed", "Removed rules"),
           ("as_of", "As-of accuracy"), ("unchanged", "Unchanged"), ("not_in_docs", "Refuses unknowns"),
           ("current_version", "Current-version % (top-1)"), ("wrong_version", "Wrong-version chunks ↓"),
           ("attributed", "Names version"), ("conflict_p", "Conflict precision"), ("conflict_r", "Conflict recall")]


PANDAS_COLUMNS = [("overall", "Correct (all 48)"), ("version", "Asked for a version"),
                  ("latest", "No version → latest"), ("not_yet", "Feature not yet released"),
                  ("not_in_docs", "Refuses unknowns"), ("retrieval_hit", "Right section retrieved"),
                  ("top1", "Top chunk from right version"), ("wrong_version", "Wrong-version chunks ↓"),
                  ("attributed", "Names version")]


def table(runs=RUNS, columns=COLUMNS, questions: Path | None = None) -> str:
    stats = [(label, summarise(name, questions)) for name, label in runs]
    stats = [(label, s) for label, s in stats if s]
    head = "| Metric | " + " | ".join(label for label, _ in stats) + " |"
    sep = "|---|" + "---|" * len(stats)
    lines = [f"| {title} | " + " | ".join(s[key] for _, s in stats) + " |" for key, title in columns]
    return "\n".join([head, sep, *lines])


if __name__ == "__main__":
    t = table()
    tp = table(PANDAS_RUNS, PANDAS_COLUMNS, PANDAS_QUESTIONS)
    tm = table(MODEL_RUNS, PANDAS_COLUMNS, PANDAS_QUESTIONS)
    th = table(HANDBOOK_MODEL_RUNS)
    print(t + "\n\n" + tp + "\n\n" + tm + "\n\n" + th)
    if "--no-write" not in sys.argv:
        (RESULTS / "summary.md").write_text("# Handbook evaluation (62 questions)\n\n" + t +
                                            "\n\n# pandas docs evaluation (48 questions)\n\n" + tp +
                                            "\n\n# pandas: answering model comparison (placeholder prompt)\n\n" + tm +
                                            "\n\n# Handbook: answering model comparison\n\n" + th + "\n")
        print(f"\nwritten to {RESULTS / 'summary.md'}")
