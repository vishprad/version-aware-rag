"""Stage 4: the full RAG loop = Retrieve + Augment + Generate.

  Retrieve : find the 5 closest chunks           (app/retrieve.py)
  Augment  : paste them into the prompt, numbered [1]..[5]
  Generate : the LLM answers using only them, citing [n]

Run:  python -m app.rag "How many vacation days do I get?"           (version-aware)
      python -m app.rag --plain "How many vacation days do I get?"   (baseline)

Stage 8: version-aware retrieval (only versions in force on the as-of date).
Stage 9: attribution. Each source in the prompt shows its version and dates, and
the answer names the version it used. The plain baseline keeps the old prompt.
"""
import re
import sys
from dataclasses import dataclass, field
from datetime import date

from app.changes import get_changes
from app.contradictions import find_conflicts, warning_text
from app.dates import extract_as_of
from app.db import connect, current_corpus, use_corpus
from app.pandas_docs import extract_pandas_version
from app.llm import generate
from app.retrieve import Retrieved, search

NOT_FOUND = "I couldn't find this in the documents."

SYSTEM_PROMPT = f"""You are a helpful assistant that answers questions about company documents.

Rules:
1. Use ONLY the numbered sources given to you. Never use outside knowledge.
2. After every fact, cite its source number in square brackets, like [1] or [2].
3. If the sources do not contain the answer, reply with exactly: {NOT_FOUND}
4. Keep the answer short: one to three sentences."""

# Stage 9: the version-aware prompt. Every source now carries its version and the
# dates it was in force, and the model is told which date the question is about.
ATTRIBUTED_SYSTEM_PROMPT = f"""You are a helpful assistant that answers questions about company documents.
Each source shows which document version it comes from and the dates that version was in force.

Step 1. Decide if the sources contain the answer.
   If they do NOT, reply with exactly this sentence and nothing else: {NOT_FOUND}
   Never guess, and never quote text that is not in the sources.

Step 2. Only if the sources DO contain the answer:
   - Use ONLY the numbered sources. Never use outside knowledge.
   - The sources were already selected for the date the question is about. Treat them as the
     rules in force on that date, even if the question mentions a past year.
   - Start by naming the document, version and effective date you used, for example:
     "According to the Employee Handbook v3 (effective 2026-03-01), ..."
   - After every fact, cite its source number in square brackets, like [1] or [2].
   - If a CONFLICT note is given and it is about the question, say clearly that the documents
     disagree, state what each one says with its citation, and suggest confirming with the
     document owners. Do not pick a side.
   - Keep the answer short: one to four sentences."""


# Stage 12b: the same idea for software docs ("answer for MY pandas version").
PANDAS_SYSTEM_PROMPT = f"""You are a helpful assistant that answers questions about the pandas library.
The numbered sources are pandas documentation pages and release notes that existed for the pandas
version the user asked about. Each source shows its pandas version and release date.

Step 1. Decide if the sources contain the answer.
   If they do NOT, reply with exactly this sentence and nothing else: {NOT_FOUND}
   Never guess, and never use knowledge about other pandas versions.

Step 2. Only if the sources DO contain the answer:
   - Use ONLY the numbered sources. Never use outside knowledge.
   - Write your answer in this format, replacing everything in <angle brackets>:
     According to the pandas <version> <user guide or release notes>, <the answer to the question> [<source number>].
   - After every fact, cite its source number in square brackets, like [1] or [2].
   - You may show a short code line, but only one that appears in the sources.
   - Keep the answer short: one to four sentences."""


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Retrieved]
    cited: list[int] = field(default_factory=list)   # which [n] the answer actually used
    as_of: date | None = None                        # Stage 8: date the search was filtered to
    as_of_from_question: bool = False
    changes: list[dict] = field(default_factory=list)  # Stage 10: change-log entries used
    conflicts: list = field(default_factory=list)       # Stage 11: contradictions between sources
    library_version: str | None = None                  # Stage 12b: "1.5" from "in pandas 1.5"


def build_prompt(question: str, sources: list[Retrieved]) -> str:
    """Augment (baseline): number each chunk so the LLM can point to it. No versions or dates."""
    blocks = [f"[{i}] {s.title}, section {s.section}\n{s.text.split(chr(10), 1)[1]}"
              for i, s in enumerate(sources, 1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def source_label(s: Retrieved) -> str:
    """'Employee Handbook v2, in force 2025-04-01 to 2026-03-01 (superseded)'"""
    title = s.title.replace("Kestrel Analytics ", "")
    period = f"in force from {s.effective_from}" if not s.effective_to \
        else f"in force {s.effective_from} to {s.effective_to}"
    if getattr(s, "label", ""):          # Stage 12b software docs: releases, not "in force" periods
        return f"{title} ({s.label}, released {s.effective_from})"
    return f"{title} v{s.version}, {period}" + (f" ({s.status})" if s.status else "")


def build_attributed_prompt(question: str, sources: list[Retrieved], as_of: date,
                            conflicts: list | None = None, about: str | None = None) -> str:
    """Augment (Stage 9): every source carries its version + dates; the as-of date is stated.
    Stage 11: contradictions found between sources are added as CONFLICT notes."""
    blocks = [f"[{i}] {source_label(s)}. Section: {s.section}\n{s.text.split(chr(10), 1)[1]}"
              for i, s in enumerate(sources, 1)]
    notes = "".join(f'\nCONFLICT between [{c.source_a}] and [{c.source_b}]: "{c.sentence_a}" '
                    f'vs "{c.sentence_b}"' for c in (conflicts or []))
    return ("Sources:\n\n" + "\n\n".join(blocks) + ("\n" + notes if notes else "") +
            f"\n\n{about or f'The question is about the rules in force on {as_of}.'}\nQuestion: {question}")


# ---- Stage 10: "what changed?" questions are answered from the change log ----
# Similarity search can't answer them: "what changed" isn't written in any document;
# it only exists BETWEEN two versions. So we route these questions to the change log.
CHANGE_QUESTION = re.compile(
    r"\b(what('s| has| have)? changed|what'?s new|what is new|changes? (?:(?:were|have been) )?(in|to|between|made|since)|"
    r"(latest|last|recent) (update|version|change)|differences?|updated)\b", re.I)
VERSION_IN_QUESTION = re.compile(r"\b(?:v|version\s*)(\d+)\b", re.I)

CHANGES_SYSTEM_PROMPT = """You summarise document changes for employees.
You get a numbered list of changes between two versions of a document.
Start with: "In the <document> v<new> (effective <date>), compared with v<old>:" and then list
each change in plain words, citing its number like [1]. Use ONLY the listed changes."""


def is_change_question(question: str) -> bool:
    return bool(CHANGE_QUESTION.search(question))


def which_document(question: str) -> str:
    q = question.lower()
    return "it-security-policy" if any(w in q for w in ("it policy", "security", "password", "laptop")) \
        else "employee-handbook"


def answer_changes(question: str) -> Answer:
    doc = which_document(question)
    m = VERSION_IN_QUESTION.search(question)
    with connect() as conn:
        changes = get_changes(conn, doc, int(m.group(1)) if m else None)
    if not changes:
        return Answer(question, "No changes are recorded for that document version.", [], [])
    c0 = changes[0]
    lines = []
    for i, c in enumerate(changes, 1):
        if c["change_type"] == "modified" and len(c["summary"]) > 100:
            # a rewritten section: the word diff is a jumble, so give the full before/after text
            lines.append(f"[{i}] {c['section']} (rewritten)\n    BEFORE: {c['old_text']}\n    AFTER: {c['new_text']}")
        else:
            lines.append(f"[{i}] {c['section']} ({c['change_type']}): {c['summary']}")
    user = (f"Document: {c0['title'].replace('Kestrel Analytics ', '')}\n"
            f"Old version: v{c0['from_version']}  New version: v{c0['to_version']} "
            f"(effective {c0['effective_from']})\n\nChanges:\n" + "\n".join(lines) +
            f"\n\nQuestion: {question}")
    text = generate(CHANGES_SYSTEM_PROMPT, user, max_tokens=500)
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(changes)})
    return Answer(question, text, [], cited, changes=changes)


COPIED_DOTS = re.compile(r"(\(effective [^)]*\)),?\s*\.\.\.\s*(\[\d+\])?\s*,?\s*")


def remove_copied_dots(text: str) -> str:
    """llama3.2 sometimes copies the "..." from the prompt's example:
    '(effective 2026-03-01), ... [2], Employees who...' → '(effective 2026-03-01) [2], employees who...'.
    A template prompt avoided it but cost citations (93% → 82%), so we keep the prompt and clean up in code."""
    def fix(m: re.Match) -> str:
        return f"{m.group(1)}{' ' + m.group(2) if m.group(2) else ''}, "
    out = COPIED_DOTS.sub(fix, text, count=1)
    if out != text:                                   # 'Employees' → 'employees' after the comma
        i = out.index(", ", out.index("(effective")) + 2
        out = out[:i] + out[i:i + 1].lower() + out[i + 1:]
    return out


def answer(question: str, k: int = 5, plain: bool = False, as_of: date | None = None,
           check_conflicts: bool | None = None, hybrid: bool = False, rerank: bool = False) -> Answer:
    """plain=True: Stage 3-6 baseline (all versions). Otherwise version-aware (Stage 8):
    search only versions in force on as_of (given, or read from the question, or today).
    Stage 12b: in the pandas corpus, "pandas 1.5" in the question sets as_of to that release date."""
    pandas = current_corpus.get() == "pandas"
    if not plain and not pandas and is_change_question(question):     # Stage 10 (handbook only)
        return answer_changes(question)
    from_q, lib_version = False, None
    if not plain and as_of is None:
        found = extract_pandas_version(question) if pandas else None
        if found:
            (lib_version, as_of), from_q = found, True
        else:
            as_of, from_q = extract_as_of(question)
    sources = search(question, k=k, as_of=as_of, plain=plain, hybrid=hybrid, rerank=rerank)   # Retrieve
    conflicts = []
    if plain:                                                          # Augment + Generate
        text = generate(SYSTEM_PROMPT, build_prompt(question, sources))
    elif pandas:
        # No conflict check: release notes of different versions are SUPPOSED to differ.
        about = (f"The question is about pandas {lib_version} (docs as of its release, {as_of})."
                 if lib_version else f"The question is about the latest pandas docs (as of {as_of}).")
        text = generate(PANDAS_SYSTEM_PROMPT, build_attributed_prompt(question, sources, as_of, about=about))
    else:
        if check_conflicts is not False:                               # Stage 11
            conflicts = find_conflicts(sources, question)
        text = generate(ATTRIBUTED_SYSTEM_PROMPT, build_attributed_prompt(question, sources, as_of, conflicts))
        text = remove_copied_dots(text)
        text += warning_text(conflicts)        # added by code, so it can't be forgotten
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(sources)})
    return Answer(question, text, sources, cited, None if plain else as_of, from_q,
                  conflicts=conflicts, library_version=lib_version)


if __name__ == "__main__":
    args = sys.argv[1:]
    plain = "--plain" in args
    corpus = "pandas" if "--pandas" in args else "handbook"
    q = " ".join(a for a in args if a not in ("--plain", "--pandas")) or "How many vacation days do I get?"
    with use_corpus(corpus):
        a = answer(q, plain=plain)
    mode = "plain (all versions)" if plain else f"version-aware, as of {a.as_of}"
    if a.changes:
        mode = "change log"
    print(f"Q: {a.question}\nMode: {mode}\n\nA: {a.text}\n")
    print("Sources given to the LLM (* = cited in the answer):")
    for c in a.conflicts:
        print(f"⚠️  CONFLICT [{c.source_a}] vs [{c.source_b}] ({c.score:.2f}): \"{c.sentence_a}\" vs \"{c.sentence_b}\"")
    for i, s in enumerate(a.sources, 1):
        mark = "*" if i in a.cited else " "
        print(f" {mark}[{i}] {source_label(s)} | {s.section} | distance {s.distance:.3f}")
