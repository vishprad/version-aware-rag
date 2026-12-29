"""Stage 11: detect contradictions between DIFFERENT documents that are both in force.

Date filtering can't fix this: neither document is outdated, they just disagree
(e.g. the IT policy says "on-site 3 days a week", the handbook says "fully remote").

How:
  1. take chunks from two different documents
  2. split them into sentences; keep sentence pairs about the same topic
     (embedding similarity above SIM_THRESHOLD), since comparing unrelated sentences is pointless
  3. ask an NLI model (natural language inference) for each pair:
     contradiction / entailment / neutral
  4. flag pairs whose contradiction probability is at least NLI_THRESHOLD

Run:  python -m app.contradictions      scan every document in force today
"""
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from itertools import combinations

import numpy as np
from sentence_transformers import CrossEncoder

from app.embed import embed_compare as embed_texts   # MiniLM, whatever the search model

NLI_MODEL = "cross-encoder/nli-deberta-v3-base"   # labels: 0 contradiction, 1 entailment, 2 neutral
NLI_THRESHOLD = 0.8      # how sure the model must be before we warn the user
SIM_THRESHOLD = 0.45     # only compare sentences that are about the same topic
QUESTION_SIM = 0.40      # in answers: the conflict (with section titles) must be about the question


@dataclass
class Conflict:
    doc_a: str
    section_a: str
    sentence_a: str
    doc_b: str
    section_b: str
    sentence_b: str
    score: float          # contradiction probability, 0..1
    source_a: int = 0     # source numbers [n] in the answer prompt (0 = not from an answer)
    source_b: int = 0


@lru_cache(maxsize=1)
def get_nli() -> CrossEncoder:
    return CrossEncoder(NLI_MODEL)


def split_sentences(text: str) -> list[str]:
    body = text.split("\n", 1)[1] if "\n" in text else text      # drop the section title line
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if len(s.split()) >= 4]


def contradiction_scores(pairs: list[tuple[str, str]]) -> np.ndarray:
    """NLI in BOTH directions (A vs B and B vs A), then AVERAGE the contradiction probability.
    - the higher of the two: too many false alarms (labelled pairs precision 75%), e.g.
      "arrange your day as you see fit" vs "on-site 3 days a week" only looks contradictory one way
    - the lower of the two: too strict on real text ("may ALSO claim $750" vs "$500" scores 0.61 one way)
    - the average: precision 92% / recall 92% on pairs, and both real conflicts in the corpus scan"""
    if not pairs:
        return np.array([])
    nli = get_nli()
    forward = nli.predict(pairs, apply_softmax=True)[:, 0]
    backward = nli.predict([(b, a) for a, b in pairs], apply_softmax=True)[:, 0]
    return (forward + backward) / 2


def compare_chunks(a, b) -> Conflict | None:
    """Most contradictory same-topic sentence pair between two chunks (or None)."""
    sa, sb = split_sentences(a.text), split_sentences(b.text)
    if not sa or not sb:
        return None
    ea, eb = embed_texts(sa), embed_texts(sb)
    sims = ea @ eb.T
    candidates = [(i, j) for i in range(len(sa)) for j in range(len(sb)) if sims[i, j] >= SIM_THRESHOLD]
    if not candidates:
        return None
    scores = contradiction_scores([(sa[i], sb[j]) for i, j in candidates])
    best = int(np.argmax(scores))
    if scores[best] < NLI_THRESHOLD:
        return None
    i, j = candidates[best]
    return Conflict(a.title, a.section, sa[i], b.title, b.section, sb[j], round(float(scores[best]), 3))


def find_conflicts(sources: list, question: str | None = None) -> list[Conflict]:
    """Check every pair of retrieved chunks that come from DIFFERENT documents.
    With a question: keep only conflicts that are about the question. Each sentence gets its section
    title first ("Remote Work: Every employee must spend one week per quarter in person..."), because
    the bare sentence never says "remote" and looked unrelated to "Can I work fully remotely?"."""
    conflicts = []
    for (ia, a), (ib, b) in combinations(enumerate(sources, 1), 2):
        if a.document_id == b.document_id:
            continue
        if c := compare_chunks(a, b):
            c.source_a, c.source_b = ia, ib
            conflicts.append(c)
    if question and conflicts:
        q = embed_texts([question])[0]
        def titled(section: str, sentence: str) -> str:
            return f"{section.split('. ', 1)[-1]}: {sentence}"
        conflicts = [c for c in conflicts
                     if float(np.mean(embed_texts([titled(c.section_a, c.sentence_a),
                                                   titled(c.section_b, c.sentence_b)]) @ q)) >= QUESTION_SIM]
    return conflicts


def warning_text(conflicts: list[Conflict]) -> str:
    """A warning written by our code, not the LLM, so it always appears."""
    if not conflicts:
        return ""
    def short(title: str) -> str:
        return title.replace("Kestrel Analytics ", "")
    parts = [f'\n\n**Conflict {n}:**\n'
             f'- {short(c.doc_a)}, {c.section_a} [{c.source_a}]: "{c.sentence_a}"\n'
             f'- {short(c.doc_b)}, {c.section_b} [{c.source_b}]: "{c.sentence_b}"'
             for n, c in enumerate(conflicts, 1)]
    return ("\n\n⚠️ **These current documents disagree.** Please confirm with the document owners."
            + "".join(parts))


def scan(as_of: date | None = None, chunk_sim: float = 0.4) -> list[Conflict]:
    """Scan ALL chunks in force on as_of for cross-document conflicts (a report for document owners)."""
    from app.db import connect
    from app.retrieve import Retrieved
    with connect() as conn:
        rows = conn.execute(
            """SELECT c.text, c.section, d.title, d.document_id, d.version, d.effective_from, c.embedding
               FROM chunks c JOIN doc_versions d ON d.id = c.doc_version_id
               WHERE d.effective_from <= %(d)s AND (d.effective_to IS NULL OR d.effective_to > %(d)s)""",
            {"d": as_of or date.today()},
        ).fetchall()
    chunks = [Retrieved(r[0], r[1], r[2], r[3], r[4], str(r[5]), 0.0) for r in rows]
    vecs = np.array([r[6].to_numpy() for r in rows])   # pgvector Vector -> numpy array
    conflicts = []
    for i, j in combinations(range(len(chunks)), 2):
        if chunks[i].document_id == chunks[j].document_id or float(vecs[i] @ vecs[j]) < chunk_sim:
            continue                       # same document, or clearly different topics
        if c := compare_chunks(chunks[i], chunks[j]):
            conflicts.append(c)
    return sorted(conflicts, key=lambda c: -c.score)


if __name__ == "__main__":
    found = scan()
    print(f"{len(found)} conflict(s) between documents in force today:\n")
    for c in found:
        print(f"⚠️  {c.score:.2f}  {c.doc_a} · {c.section_a}\n     \"{c.sentence_a}\"\n"
              f"   vs {c.doc_b} · {c.section_b}\n     \"{c.sentence_b}\"\n")
