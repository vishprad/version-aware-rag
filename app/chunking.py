"""Stage 2: split documents into chunks.

A chunk = one small piece of a document + information about where it came from.
We split at each "## " heading (one section = one topic = one chunk). A section
longer than MAX_TOKENS is cut into overlapping windows, so no chunk is too long
for the embedding model (all-MiniLM-L6-v2 reads at most 256 tokens).
"""
import re
from dataclasses import dataclass
from pathlib import Path

import tiktoken

MAX_TOKENS = 200      # safely below the embedding model's 256-token limit
OVERLAP_TOKENS = 30   # repeated between windows so no sentence is lost at a cut

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_enc.encode(text))


@dataclass
class Chunk:
    text: str          # what gets embedded and shown to the LLM
    document_id: str   # same for every version, e.g. "employee-handbook"
    title: str         # "Kestrel Analytics Employee Handbook"
    version: int       # 1, 2, 3 ...
    effective_from: str  # "2026-03-01"
    section: str       # "4. Annual Vacation"
    chunk_index: int   # position of this chunk inside the document
    label: str = ""    # Stage 12b: readable version name, e.g. "pandas 2.2" (empty = "v3")


def parse_document(path: Path) -> tuple[dict, str]:
    """Split a file into its metadata header (between the --- lines) and its body."""
    raw = path.read_text()
    _, header, body = raw.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    meta["version"] = int(meta["version"])
    return meta, body.strip()


def token_windows(text: str) -> list[str]:
    """Cut text into MAX_TOKENS pieces that overlap by OVERLAP_TOKENS (may cut mid-sentence)."""
    tokens = _enc.encode(text)
    windows, start = [], 0
    step = MAX_TOKENS - OVERLAP_TOKENS
    while start < len(tokens):
        windows.append(_enc.decode(tokens[start:start + MAX_TOKENS]))
        start += step
    return windows


def split_sentences(text: str) -> list[str]:
    """Sentences, but keep each line of a code block (indented) as its own unit."""
    units = []
    for para in re.split(r"\n\s*\n", text):
        if para.startswith(("    ", "\t", ">>>", "   ")):
            units.append(para)                      # code / examples / tables: keep together
        else:
            units += [u for u in re.split(r"(?<=[.!?])\s+", para.strip()) if u]
        if units:
            units[-1] += PARA_END                   # remember where the paragraph ended
    return units


PARA_END = "\u2029"                                # invisible marker: paragraph break


def join_units(units: list[str]) -> str:
    """Sentences of one paragraph joined by spaces; paragraphs (and code) keep their line breaks."""
    return " ".join(units).replace(PARA_END + " ", "\n\n").replace(PARA_END, "").strip()


def split_into_windows(text: str) -> list[str]:
    """Stage 12b: pack whole sentences into pieces of at most MAX_TOKENS.
    The last sentence(s) of a piece (up to OVERLAP_TOKENS) are repeated at the start of the next,
    so no idea is lost at a cut. Real docs have long sections; cutting mid-sentence
    ("...the default is now") made chunks that answered nothing.
    A single sentence longer than MAX_TOKENS falls back to token windows."""
    if count_tokens(text) <= MAX_TOKENS:
        return [text]
    windows, current = [], []
    for unit in split_sentences(text):
        if count_tokens(unit) > MAX_TOKENS:          # e.g. a long code block or table
            if current:
                windows.append(join_units(current))
                current = []
            windows += token_windows(unit.replace(PARA_END, ""))
            continue
        if current and count_tokens(join_units(current + [unit])) > MAX_TOKENS:
            windows.append(join_units(current))
            overlap = []                              # carry the tail sentences over
            for prev in reversed(current):
                if count_tokens(join_units([prev] + overlap)) > OVERLAP_TOKENS:
                    break
                overlap.insert(0, prev)
            current = overlap
        current.append(unit)
    if current:
        windows.append(join_units(current))
    return windows


def chunk_document(path: Path) -> list[Chunk]:
    meta, body = parse_document(path)
    chunks: list[Chunk] = []
    for block in body.split("\n## ")[1:]:          # [0] is the "# Title" line
        section, _, content = block.partition("\n")
        if not content.strip():                     # a heading with nothing under it
            continue
        for piece in split_into_windows(content.strip()):
            # Put the section name inside the text too: it helps the embedding
            # know what the chunk is about ("Annual Vacation" + the details).
            chunks.append(Chunk(
                text=f"{section}\n{piece}",
                document_id=meta["document_id"],
                title=meta["title"],
                version=meta["version"],
                effective_from=meta["effective_from"],
                section=section,
                chunk_index=len(chunks),
                label=meta.get("label", ""),
            ))
    return chunks


if __name__ == "__main__":
    # Try it:  python -m app.chunking data/handbook/v3.md
    import sys
    for c in chunk_document(Path(sys.argv[1])):
        print(f"[{c.chunk_index}] v{c.version} | {c.section} | {count_tokens(c.text)} tokens")
        print("    " + c.text.splitlines()[1][:90] + "...")
