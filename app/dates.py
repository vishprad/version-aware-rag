"""Stage 8: work out which date a question is about (its "as-of date").

  "How many vacation days do I get?"          -> today
  "How many vacation days did we get in 2024?" -> 2024-12-31
  "What was the policy in March 2025?"         -> 2025-03-31
  "What applied on 2025-02-10?"                -> 2025-02-10
  "What was the stipend last year?"            -> 31 Dec of last year

For a whole year or month we pick its LAST day: "the policy in 2025" then means
"the rules as they stood at the end of 2025". This is a choice: 2025 actually had
two handbook versions (v1 until April, v2 after). We note it as a limitation.
Simple patterns (regular expressions) are enough for our questions; an LLM could
extract dates from messier wording, at the cost of an extra call per question.
"""
import calendar
import re
from datetime import date

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})

ISO_DATE = re.compile(r"\b(19|20)(\d{2})-(\d{2})-(\d{2})\b")
MONTH_YEAR = re.compile(r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?\s+((?:19|20)\d{2})\b", re.I)
YEAR = re.compile(r"(?<![\d$,.])\b((?:19|20)\d{2})\b(?!\d|,\d)")   # "in 2025," yes; "$2,000" no


def end_of_month(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def extract_as_of(question: str, today: date | None = None) -> tuple[date, bool]:
    """Return (as_of_date, came_from_question). Defaults to today."""
    today = today or date.today()
    q = question.lower()

    if m := ISO_DATE.search(q):
        return date(int(m.group(1) + m.group(2)), int(m.group(3)), int(m.group(4))), True
    if m := MONTH_YEAR.search(q):
        d = end_of_month(int(m.group(2)), MONTHS[m.group(1).lower()])
        return min(d, today), True
    if "last year" in q:
        return date(today.year - 1, 12, 31), True
    if m := YEAR.search(q):
        d = date(int(m.group(1)), 12, 31)
        return min(d, today), True       # "in 2026" (this year) means "as of today"
    return today, False
