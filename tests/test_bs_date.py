"""Tests for Bikram Sambat (BS) date parsing and calendar validation."""

import datetime as dt

from legal_rag.validation.bs_date import parse_and_validate_bs_date


def test_valid_bs_date_devanagari_and_weekday() -> None:
    res = parse_and_validate_bs_date("२०८०।०५।१२।४", today=dt.date(2026, 11, 27))
    assert res.is_valid
    assert not res.is_future
    assert (res.year, res.month, res.day, res.weekday) == (2080, 5, 12, 4)
    assert res.norm == "2080-05-12"


def test_invalid_month_and_day() -> None:
    bad_month = parse_and_validate_bs_date("२०८०।१५।१०")
    assert not bad_month.is_valid
    assert "month" in (bad_month.error_reason or "").lower()

    # 2080 Poush (month 9) has 29 days
    bad_day = parse_and_validate_bs_date("२०८०।०९।३०")
    assert not bad_day.is_valid
    assert "day" in (bad_day.error_reason or "").lower()

    # 2080 Shrawan (month 4) has 32 days (valid)
    valid_32 = parse_and_validate_bs_date("२०८०।०४।३२", today=dt.date(2026, 11, 27))
    assert valid_32.is_valid


def test_year_bounds_and_future_check() -> None:
    too_old = parse_and_validate_bs_date("1850-01-01")
    assert not too_old.is_valid

    future = parse_and_validate_bs_date("२०९०।०१।०१", today=dt.date(2026, 11, 27))
    assert future.is_valid
    assert future.is_future
