from datetime import date

from app.dates import extract_as_of

TODAY = date(2026, 12, 27)


def test_no_date_means_today():
    assert extract_as_of("How many vacation days do I get?", TODAY) == (TODAY, False)


def test_year():
    assert extract_as_of("Vacation days in 2024?", TODAY) == (date(2024, 12, 31), True)


def test_current_year_means_today():
    assert extract_as_of("What applies in 2026?", TODAY) == (TODAY, True)


def test_month_and_year():
    assert extract_as_of("What was the policy in March 2025?", TODAY) == (date(2025, 3, 31), True)
    assert extract_as_of("Policy in Sep 2024?", TODAY) == (date(2024, 9, 30), True)


def test_iso_date():
    assert extract_as_of("What applied on 2025-02-10?", TODAY) == (date(2025, 2, 10), True)


def test_last_year():
    assert extract_as_of("What was the stipend last year?", TODAY) == (date(2025, 12, 31), True)


def test_money_is_not_a_year():
    assert extract_as_of("Do I need approval for a $2,000 expense?", TODAY) == (TODAY, False)
    assert extract_as_of("Is the budget $1,500?", TODAY) == (TODAY, False)


def test_year_followed_by_comma():
    """Bug found in Stage 8: 'In 2025, how many...' was read as today."""
    assert extract_as_of("In 2025, how many remote days were allowed?", TODAY) == (date(2025, 12, 31), True)
