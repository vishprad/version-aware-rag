"""Stage 12: how good is contradiction detection? Precision and recall.

  precision = of the warnings we raised, how many were real conflicts?
  recall    = of the real conflicts, how many did we catch?

Two tests:
  A. sentence pairs (eval/contradiction_pairs.jsonl, 30 hand-labelled pairs):
     is the NLI model itself good at telling contradiction from compatible?
  B. the whole corpus scan at two sentence-similarity settings, scored against the
     list of real conflicts we planted (TRUE_CONFLICTS below).

Run:  .venv/bin/python -m eval.contradiction_eval
"""
import json
from pathlib import Path

import app.contradictions as con

PAIRS = Path("eval/contradiction_pairs.jsonl")
TRUE_CONFLICTS = {   # (handbook section, IT policy section) pairs that really disagree
    frozenset({"7. Remote Work", "4. Network Access and On-site Work"}),
    frozenset({"8. Equipment and Home Office", "5. Home Office Equipment"}),
}


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def sentence_pairs(threshold: float = con.NLI_THRESHOLD) -> dict:
    pairs = [json.loads(line) for line in PAIRS.read_text().splitlines() if line.strip()]
    scores = con.contradiction_scores([(p["a"], p["b"]) for p in pairs])
    tp = fp = fn = 0
    mistakes = []
    for p, s in zip(pairs, scores):
        predicted = s >= threshold
        tp += predicted and p["contradiction"]
        fp += predicted and not p["contradiction"]
        fn += (not predicted) and p["contradiction"]
        if predicted != p["contradiction"]:
            mistakes.append(f'{"false alarm" if predicted else "missed"} ({s:.2f}): {p["note"]} | {p["a"][:50]}')
    precision, recall, f1 = prf(tp, fp, fn)
    return {"n": len(pairs), "precision": precision, "recall": recall, "f1": f1, "mistakes": mistakes}


def corpus_scan(sim_threshold: float) -> dict:
    old = con.SIM_THRESHOLD
    con.SIM_THRESHOLD = sim_threshold
    try:
        found = {frozenset({c.section_a, c.section_b}) for c in con.scan()}
    finally:
        con.SIM_THRESHOLD = old
    tp, fp, fn = len(found & TRUE_CONFLICTS), len(found - TRUE_CONFLICTS), len(TRUE_CONFLICTS - found)
    precision, recall, f1 = prf(tp, fp, fn)
    return {"sim_threshold": sim_threshold, "flagged": len(found), "precision": precision,
            "recall": recall, "f1": f1, "false_alarms": sorted(" vs ".join(sorted(f)) for f in found - TRUE_CONFLICTS)}


def run() -> dict:
    a = sentence_pairs()
    print(f"A. NLI on {a['n']} labelled sentence pairs (threshold {con.NLI_THRESHOLD}):")
    print(f"   precision {a['precision']:.0%}  recall {a['recall']:.0%}  F1 {a['f1']:.2f}")
    for m in a["mistakes"]:
        print(f"   - {m}")
    print("\nB. Corpus scan vs the 2 planted conflicts:")
    scans = [corpus_scan(t) for t in (0.45, 0.35)]
    for s in scans:
        print(f"   sentence similarity >= {s['sim_threshold']}: flagged {s['flagged']} section pairs | "
              f"precision {s['precision']:.0%}  recall {s['recall']:.0%}  F1 {s['f1']:.2f}")
        for f in s["false_alarms"]:
            print(f"      false alarm: {f}")
    out = {"sentence_pairs": a, "corpus_scan": scans}
    Path("results").mkdir(exist_ok=True)
    Path("results/contradictions.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run()
