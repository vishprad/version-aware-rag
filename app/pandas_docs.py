"""Stage 12b: a real corpus, the pandas docs, for an "answer for MY version" assistant.

Two kinds of documents, and they behave differently over time:

  user guide pages   VERSIONED: the 2.2 page replaces the 2.0 page, which replaced the 1.5 page.
                     Same model as the handbook: version 1/2/3, effective_from = release date.
  release notes      NEVER replaced: "What's new in 2.0.0" stays true forever. Each is its own
                     document that starts applying on its release date.

So "in pandas 1.5" = as of the 1.5 release date: the 1.5 user guide + release notes up to 1.5.
Nothing from 2.0 exists yet on that date, exactly like a 1.5 user's world.

Steps:  fetch .rst files from GitHub (once)  →  convert to our markdown format  →  ingest
Run:    python -m app.pandas_docs            (fetch + convert + ingest into the "pandas" corpus)

The pandas documentation is BSD-3-Clause licensed (https://github.com/pandas-dev/pandas).
"""
import re
import ssl
import sys
import urllib.request
from datetime import date
from pathlib import Path

import certifi

RAW = "https://raw.githubusercontent.com/pandas-dev/pandas/{tag}/doc/source/{path}"
ROOT = Path("data/pandas")

# Release dates, from each release's "What's new in X (date)" header.
RELEASES = {"1.5": date(2022, 9, 19), "2.0": date(2023, 4, 3), "2.1": date(2023, 8, 30), "2.2": date(2024, 1, 19)}

GUIDE_VERSIONS = ["1.5", "2.0", "2.2"]            # user guide snapshots we ingest
GUIDE_PAGES = ["merging", "copy_on_write", "pyarrow", "missing_data", "timeseries"]
NOTES = ["1.5", "2.0", "2.1", "2.2"]              # release notes we ingest

HEADING_CHARS = "=-~^\"'`#*+"


def fetch(tag: str, path: str) -> str | None:
    """Download one file once; keep the raw copy under data/pandas/raw/ so runs are reproducible."""
    local = ROOT / "raw" / tag / path
    if local.exists():
        return local.read_text()
    try:
        # python.org builds of Python on macOS ship without CA certificates: use certifi's bundle
        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(RAW.format(tag=tag, path=path), timeout=30, context=ctx) as r:
            text = r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        if e.code == 404:                            # page didn't exist in that version
            return None
        raise
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(text)
    return text


# ---------------- reStructuredText → our "## section" markdown ----------------
def clean_inline(line: str) -> str:
    line = re.sub(r"\s*\(:issue:`\d+`(, :issue:`\d+`)*\)", "", line)       # (:issue:`123`)
    line = re.sub(r":(?:issue|ref|doc):`([^`<]*?)\s*(?:<[^>]*>)?`", r"\1", line)
    line = re.sub(r":\w+:`~?([^`]+)`", lambda m: m.group(1).split(".")[-1] if m.group(0).count("~") else m.group(1), line)
    line = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", line)                  # `text <url>`_
    line = line.replace("``", "`")
    return line


DIRECTIVES = {
    "versionadded": "New in version {}.",
    "versionchanged": "Changed in version {}:",
    "deprecated": "Deprecated since version {}:",
    "note": "Note:",
    "warning": "Warning:",
    "important": "Important:",
}


def rst_to_markdown(rst: str, title: str, front: dict) -> str:
    lines = rst.splitlines()
    out, stack, levels = [], [], []          # stack = current heading path; levels = underline chars seen
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        # heading: text line followed by an underline of one repeated character
        if (line.strip() and nxt and len(set(nxt.strip())) == 1 and nxt.strip()[0] in HEADING_CHARS
                and len(nxt.strip()) >= len(line.strip()) - 2 and not line.startswith(" ")):
            ch = nxt.strip()[0]
            if ch not in levels:
                levels.append(ch)
            depth = levels.index(ch)
            stack = stack[:depth] + [clean_inline(line.strip())]
            # Keep the parent heading for context: "Removal of prior deprecations › DataFrame.append"
            out.append("\n## " + " › ".join(stack[-2:]) + "\n")
            i += 2
            continue
        stripped = line.strip()
        if set(stripped) <= set(HEADING_CHARS) and len(stripped) > 3:     # overline of a title
            i += 1
            continue
        m = re.match(r"\s*\.\. (\w[\w-]*)::\s*(.*)", line)
        if m:
            name, arg = m.groups()
            if name in DIRECTIVES:
                out.append(DIRECTIVES[name].format(arg.strip()) if "{}" in DIRECTIVES[name] else DIRECTIVES[name])
            elif name in {"ipython", "code-block", "code", "sourcecode"}:
                out.append("")                                            # the indented code follows
            i += 1
            while i < len(lines) and re.match(r"\s+:\w+:", lines[i]):       # directive options
                i += 1
            continue
        if stripped.startswith((".. ", "{{", "@savefig", "@suppress")) or stripped == "..":
            i += 1                                                        # comments, labels, templates
            continue
        out.append(clean_inline(line.rstrip()))
        i += 1
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    header = "\n".join(f"{k}: {v}" for k, v in front.items())
    return f"---\n{header}\n---\n\n# {title}\n{body}\n"


def page_title(rst: str, fallback: str) -> str:
    lines = rst.splitlines()
    for a, b in zip(lines, lines[1:]):
        if a.strip() and b.strip() and len(set(b.strip())) == 1 and b.strip()[0] in HEADING_CHARS \
                and not a.startswith((".", " ", "{")):
            return clean_inline(a.strip())
    return fallback


def build() -> list[Path]:
    files = []
    for page in GUIDE_PAGES:
        version = 0
        for v in GUIDE_VERSIONS:
            rst = fetch(f"v{v}.0", f"user_guide/{page}.rst")
            if rst is None:
                print(f"  {page}: not in pandas {v} (added later)")
                continue
            version += 1
            title = "pandas User Guide: " + page_title(rst, page)
            out = ROOT / "md" / f"guide-{page}" / f"{v}.md"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(rst_to_markdown(rst, title, {
                "document_id": f"pandas-guide-{page}", "title": title, "version": version,
                "effective_from": RELEASES[v], "label": f"pandas {v}"}))
            files.append(out)
    for v in NOTES:
        rst = fetch(f"v{v}.0", f"whatsnew/v{v}.0.rst")
        title = f"pandas {v}.0 release notes"
        out = ROOT / "md" / "whatsnew" / f"{v}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rst_to_markdown(rst, title, {
            "document_id": f"pandas-whatsnew-{v}", "title": title, "version": 1,
            "effective_from": RELEASES[v], "label": f"pandas {v}.0"}))
        files.append(out)
    return files


# ---------------- "in pandas 1.5" → the as-of date of that release ----------------
LIB_VERSION = re.compile(r"\b(?:pandas|version|v)\s*(\d)\.(\d+)(?:\.\d+)?\b", re.I)


def extract_pandas_version(question: str) -> tuple[str, date] | None:
    """'How do I add rows in pandas 1.5?' → ('1.5', 2022-09-19).
    A version we don't have (2.1 user guide) maps to the latest release at or before it."""
    m = LIB_VERSION.search(question)
    if not m:
        return None
    asked = (int(m.group(1)), int(m.group(2)))
    known = sorted(RELEASES, key=lambda v: tuple(map(int, v.split("."))))
    at_or_before = [v for v in known if tuple(map(int, v.split("."))) <= asked]
    v = at_or_before[-1] if at_or_before else known[0]
    return f"{m.group(1)}.{m.group(2)}", RELEASES[v]


if __name__ == "__main__":
    from app.db import use_corpus
    from app.ingest import ingest
    paths = build()
    print(f"converted {len(paths)} files")
    if "--no-ingest" not in sys.argv:
        with use_corpus("pandas"):
            ingest([str(p) for p in paths], reset=True)
