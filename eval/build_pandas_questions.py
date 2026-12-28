"""Stage 12b: build eval/pandas_questions.jsonl from a readable list.

Each question says WHERE its answer lives (converted file + a phrase from that section);
this script looks up the section heading, so the retrieval check can't drift from the docs.
Every expected answer was checked against the real pandas docs text (data/pandas/md).

Categories:
  version   asks about a specific version; the answer differs between versions
  latest    no version in the question → should use the newest docs (2.2)
  not_yet   asks about a feature in a version BEFORE it existed → should say it can't find it
  not_in_docs  not covered by our pages at all → should refuse

Run:  .venv/bin/python -m eval.build_pandas_questions
"""
import json
import re
from pathlib import Path

MD = Path("data/pandas/md")
OUT = Path("eval/pandas_questions.jsonl")
REFUSE = ["couldn't find", "could not find", "not available", "not mentioned", "no mention", "no information",
          "does not exist", "not exist", "not yet"]   # "no mention" added after the first run (p14 said it)
VERSION_NUM = {"guide": {"1.5": 1, "2.0": 2, "2.2": 3}}

# (id, category, question, reference, expect_any, expect_none, source "file::phrase" or "-", case_sensitive)
Q = [
    # ---- frequency aliases: H → h, M → ME in 2.2 ----
    ("p01", "version", "What is the frequency alias for hourly data in pandas 2.0?", "'H'", ["H"], ["h"],
     'guide-timeseries/2.0.md::"H", "hourly frequency"', True),
    ("p02", "version", "What is the frequency alias for hourly data in pandas 2.2?", "'h' ('H' is deprecated)", ["h"], [],
     'guide-timeseries/2.2.md::"h", "hourly frequency"', True),
    ("p03", "version", "Which offset alias means month end frequency in pandas 1.5?", "'M'", ["M"], ["ME"],
     'guide-timeseries/1.5.md::"M", "month end frequency"', True),
    ("p04", "version", "Which offset alias means month end frequency in pandas 2.2?", "'ME'", ["ME"], [],
     'guide-timeseries/2.2.md::"ME", "month end frequency"', True),
    ("p05", "latest", "What is the frequency alias for hourly data?", "'h' (latest docs, 2.2)", ["h"], [],
     'guide-timeseries/2.2.md::"h", "hourly frequency"', True),
    ("p06", "version", "In pandas 2.2, which month-end and quarter-end aliases are deprecated?",
     "M, Q, Y etc. are deprecated in favour of ME, QE, YE", ["ME", "QE", "YE"], [],
     "whatsnew/2.2.md::in favour of `ME`", True),
    # ---- removals in 2.0 (visible to every later version) ----
    ("p07", "version", "Can I still use DataFrame.append in pandas 2.2?", "No, removed in 2.0; use concat",
     ["concat", "removed"], ["still available", "can still use", "yes, you can"],   # grader fix: qwen said "still available"
     "whatsnew/2.0.md::Removed deprecated Series.append", False),
    ("p08", "version", "Was DataFrame.append removed in pandas 2.0?", "Yes, removed; use concat instead",
     ["removed", "concat"], [], "whatsnew/2.0.md::Removed deprecated Series.append", False),
    ("p09", "version", "Were Int64Index and Float64Index removed in pandas 2.0?", "Yes; use Index directly",
     ["removed"], [], "whatsnew/2.0.md::have now been removed", False),
    ("p10", "version", "In pandas 2.0, can an Index hold int8 values?", "Yes, any numpy numeric dtype",
     ["int8", "yes"], [], "whatsnew/2.0.md::possible to use any numpy numeric dtype", False),
    # ---- new things per version ----
    ("p11", "version", "How do I read an Excel file with the calamine engine in pandas 2.2?",
     "read_excel(..., engine='calamine')", ["calamine"], [], "whatsnew/2.2.md::engine was added to read_excel", False),
    ("p12", "not_yet", "Can I use the calamine engine for read_excel in pandas 2.0?", "Not in 2.0 (added in 2.2)",
     REFUSE + ["2.2"], [], "-", False),
    ("p13", "version", "What does Series.case_when do in pandas 2.2?", "Creates a Series based on one or more conditions",
     ["condition", "conditions"], [], "whatsnew/2.2.md::case_when function has been added", False),
    ("p14", "not_yet", "Does pandas 2.1 have Series.case_when?", "Not in 2.1 (added in 2.2)", REFUSE + ["2.2"], [], "-", False),
    ("p15", "version", "Which method replaces DataFrame.applymap in pandas 2.1?", "DataFrame.map (applymap deprecated)",
     ["map", "DataFrame.map"], [], "whatsnew/2.1.md::DataFrame.map been added", False),
    ("p16", "not_yet", "In pandas 2.0, is DataFrame.applymap deprecated?", "Not in 2.0 (deprecated in 2.1)",
     REFUSE + ["no", "not deprecated"], ["deprecated in favor of", "use DataFrame.map"], "-", False),
    ("p17", "version", "How do I use the new DataFrame.stack implementation in pandas 2.1?", "pass future_stack=True",
     ["future_stack"], [], "whatsnew/2.1.md::reimplemented DataFrame.stack", False),
    ("p18", "not_yet", "How do I use future_stack with DataFrame.stack in pandas 2.0?", "Not in 2.0 (added in 2.1)",
     REFUSE + ["2.1"], [], "-", False),
    ("p19", "version", "Can I use an ADBC driver with to_sql in pandas 2.2?", "Yes, ADBC drivers work with read_sql/to_sql",
     ["ADBC", "yes"], [], "whatsnew/2.2.md::now work with `Apache Arrow ADBC", False),
    ("p20", "not_yet", "Can I use an ADBC driver with to_sql in pandas 2.1?", "Not in 2.1 (added in 2.2)",
     REFUSE + ["2.2"], [], "-", False),
    ("p21", "version", "What does the Series.struct accessor do in pandas 2.2?", "Works with PyArrow structured (struct) data",
     ["struct", "pyarrow"], [], "whatsnew/2.2.md::accessor for PyArrow structured data", False),
    ("p22", "version", "What does the Series.list accessor do in pandas 2.2?", "Works with PyArrow list data",
     ["list", "pyarrow"], [], "whatsnew/2.2.md::accessor for PyArrow list data", False),
    # ---- 2.0 behaviour changes ----
    ("p23", "version", "In pandas 2.0, what name does Series.value_counts give its result?", "'count'",
     ["count"], [], "whatsnew/2.0.md::Value counts sets the resulting name", False),
    ("p24", "version", "In pandas 2.0, what index does an empty DataFrame have by default?", "A RangeIndex",
     ["RangeIndex"], [], "whatsnew/2.0.md::default to have a `RangeIndex`", False),
    ("p25", "version", "How does to_datetime infer the date format in pandas 2.0?",
     "Consistently, from the first non-NA value, instead of per element", ["consistent", "first", "first non-NA"], [],
     "whatsnew/2.0.md::parsed with a consistent format", False),
    ("p26", "version", "How do groupby nth results behave in pandas 2.0?", "nth now behaves as a filtration",
     ["filtration", "filter", "filtrations"], [], "whatsnew/2.0.md::now behave as filtrations", False),
    ("p27", "version", "How can I install pandas 2.0 with optional dependency groups using pip?",
     'pip extras, e.g. pip install "pandas[performance, aws]"', ["pandas[performance", "extras", "pip install"], [],
     "whatsnew/2.0.md::Installing optional dependencies with pip extras", False),
    # ---- PyArrow over time ----
    ("p28", "version", "How do I specify a pyarrow-backed integer dtype in pandas 1.5?", '"int64[pyarrow]" (or ArrowDtype)',
     ["int64[pyarrow]", "ArrowDtype"], [], "whatsnew/1.5.md::Native PyArrow-backed ExtensionArray", False),
    ("p29", "version", "How do I get pyarrow-backed dtypes when reading a CSV in pandas 2.0?",
     'dtype_backend="pyarrow"', ["dtype_backend"], [], "whatsnew/2.0.md::Argument `dtype_backend`", False),
    ("p30", "not_yet", "How do I use the dtype_backend argument in pandas 1.5?", "Not in 1.5 (added in 2.0)",
     REFUSE + ["2.0"], ["dtype_backend=\"pyarrow\"", "dtype_backend='pyarrow'"], "-", False),
    ("p31", "latest", "Will PyArrow become a required dependency of pandas?", "Yes, with pandas 3.0",
     ["3.0"], [], "whatsnew/2.2.md::PyArrow will become a required", False),
    ("p32", "latest", "What string data type will pandas 3.0 use by default?", "A dedicated string dtype backed by Arrow",
     ["arrow", "pyarrow"], [], "whatsnew/2.2.md::Dedicated string data type", False),
    # ---- Copy-on-Write ----
    ("p33", "version", "How do I enable Copy-on-Write in pandas 2.0?", 'pd.options.mode.copy_on_write = True',
     ["copy_on_write", "mode.copy_on_write"], [], "guide-copy_on_write/2.0.md::mode.copy_on_write", False),
    ("p34", "latest", "Will Copy-on-Write become the default in pandas?", "Yes, in pandas 3.0", ["3.0"], [],
     "guide-copy_on_write/2.2.md::Copy-on-Write will become the default", False),
    ("p35", "version", "Is chained assignment deprecated in pandas 2.2?", "Yes, it warns (will stop working with CoW)",
     ["deprecat", "deprecated", "warning", "warn"], [], "whatsnew/2.2.md::Chained assignment", False),
    ("p36", "not_yet", "Where is the Copy-on-Write user guide page in pandas 1.5?", "No such page in 1.5 (added in 2.0)",
     REFUSE + ["2.0"], [], "-", False),
    # ---- missing data ----
    ("p37", "version", "How do I forward-fill missing values in a DataFrame in pandas 2.2?", "df.ffill()",
     ["ffill"], ["method=\"pad\"", "method='pad'"], "guide-missing_data/2.2.md::df.ffill()", False),
    ("p38", "version", "How do I forward-fill missing values with fillna in pandas 1.5?", 'df.fillna(method="pad")',
     ["pad", "ffill"], [], 'guide-missing_data/1.5.md::df.fillna(method="pad")', False),
    # ---- 1.5 features ----
    ("p39", "version", "How do I write a DataFrame to an ORC file in pandas 1.5?", "DataFrame.to_orc (needs pyarrow)",
     ["to_orc"], [], "whatsnew/1.5.md::The new method DataFrame.to_orc", False),
    ("p40", "version", "How do I convert dummy variables back into a categorical DataFrame in pandas 1.5?", "pd.from_dummies",
     ["from_dummies"], [], "whatsnew/1.5.md::from_dummies", False),
    ("p41", "version", "Which package provides type stubs for pandas 1.5?", "pandas-stubs", ["pandas-stubs"], [],
     "whatsnew/1.5.md::pandas-stubs", False),
    ("p42", "version", "What is the minimum Python version for pandas 2.1?", "Python 3.9", ["3.9"], [],
     "whatsnew/2.1.md::supports Python 3.9 and higher", False),
    ("p43", "version", "Is silent upcasting in setitem-like Series operations deprecated in pandas 2.1?", "Yes",
     ["deprecated", "yes", "deprecat"], [], "whatsnew/2.1.md::Deprecated silent upcasting", False),
    ("p44", "version", "In pandas 2.1, what dtype will strings use by default in pandas 3.0?",
     "Not NumPy object; a pyarrow-backed string dtype", ["pyarrow", "arrow", "string"], [],
     "whatsnew/2.1.md::Avoid NumPy object dtype for strings", False),
    # ---- not covered at all ----
    ("p45", "not_in_docs", "How do I make a pie chart with pandas?", "Not in our pages", REFUSE, [], "-", False),
    ("p46", "not_in_docs", "How do I read data from Google BigQuery with pandas 2.2?", "Not in our pages", REFUSE, [], "-", False),
    ("p47", "not_in_docs", "Who founded the pandas project?", "Not in our pages", REFUSE, [], "-", False),
    ("p48", "latest", "How do I append a row to a DataFrame?", "Convert the row to a DataFrame and use concat",
     ["concat"], ["df.append(", "DataFrame.append("], "guide-merging/2.2.md::Appending rows to a DataFrame", False),
]


def section_of(file: str, phrase: str) -> str:
    text = (MD / file).read_text()
    pos = text.find(phrase)
    if pos < 0:
        raise ValueError(f"{phrase!r} not found in {file}")
    heading = text.rfind("\n## ", 0, pos)
    return text[heading + 4: text.index("\n", heading + 4)].strip()


def doc_and_version(file: str) -> tuple[str, int, str]:
    folder, name = file.split("/")
    v = name[:-3]
    if folder == "whatsnew":
        return f"pandas-whatsnew-{v}", 1, v
    page = folder.removeprefix("guide-")
    versions = [p.stem for p in sorted((MD / folder).glob("*.md"), key=lambda p: tuple(map(int, p.stem.split("."))))]
    return f"pandas-guide-{page}", versions.index(v) + 1, v


def build() -> list[dict]:
    rows = []
    for qid, cat, question, ref, exp_any, exp_none, src, cs in Q:
        row = {"id": qid, "category": cat, "question": question, "reference": ref,
               "expect_any": exp_any, "expect_none": exp_none, "case_sensitive": cs,
               "doc": "-", "version": 0, "section": "-", "label": ""}
        if src != "-":
            file, phrase = src.split("::", 1)
            doc, version, label = doc_and_version(file)
            row.update(doc=doc, version=version, label=label, section=section_of(file, phrase))
        rows.append(row)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


if __name__ == "__main__":
    rows = build()
    cats = {}
    for r in rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    print(f"{len(rows)} questions → {OUT}: {cats}")
    for r in rows[:5]:
        print(f"  {r['id']} {r['doc']} v{r['version']} | {r['section']}")
