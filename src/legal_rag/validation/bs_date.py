"""Deterministic Bikram Sambat (BS) calendar validation and approximate AD conversion."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from legal_rag.extraction.normalize import devanagari_to_ascii_digits, normalize_nfc

# Exact BS month lengths (12 months: Baisakh..Chaitra) for key recent years.
# Source: standard Nepal Patro / Bikram Sambat calendar tables.
# For years outside this lookup table, we fall back to valid BS bounds (29..32 days).
BS_MONTH_DAYS: Dict[int, Tuple[int, ...]] = {
    2070: (31, 31, 31, 32, 31, 31, 29, 30, 30, 29, 30, 30),
    2071: (31, 31, 32, 31, 31, 30, 30, 30, 29, 30, 29, 31),
    2072: (31, 32, 31, 32, 31, 30, 30, 29, 30, 29, 30, 30),
    2073: (31, 32, 31, 32, 31, 30, 30, 30, 29, 29, 30, 31),
    2074: (31, 31, 31, 32, 31, 31, 30, 29, 30, 29, 30, 30),
    2075: (31, 31, 32, 31, 31, 31, 30, 29, 30, 29, 30, 30),
    2076: (31, 32, 31, 32, 31, 30, 30, 30, 29, 29, 30, 30),
    2077: (31, 32, 31, 32, 31, 30, 30, 30, 29, 30, 29, 31),
    2078: (31, 31, 31, 32, 31, 31, 30, 29, 30, 29, 30, 30),
    2079: (31, 31, 32, 31, 31, 31, 30, 29, 30, 29, 30, 30),
    2080: (31, 32, 31, 32, 31, 30, 30, 30, 29, 29, 30, 30),
    2081: (31, 31, 32, 32, 31, 30, 30, 30, 29, 30, 30, 30),
    2082: (31, 31, 32, 31, 31, 31, 30, 29, 30, 29, 30, 30),
    2083: (31, 32, 31, 32, 31, 30, 30, 30, 29, 29, 30, 30),
}

# General Nepali month max days (Ashad/Shrawan can be 32; Poush/Magh/Falgun can be 29-30)
BS_MONTH_MAX_BOUNDS: Dict[int, int] = {
    1: 31,
    2: 32,
    3: 32,
    4: 32,
    5: 32,
    6: 31,
    7: 30,
    8: 30,
    9: 30,
    10: 30,
    11: 30,
    12: 31,
}

# Matches formats like 2080.05.12, 2080।05।12।4 (with optional weekday 1-7), 2080-05-12, 2080/05/12
BS_DATE_RE = re.compile(
    r"(?P<year>(?:19|20|21)\d{2})\s*[।./\-]\s*(?P<month>\d{1,2})\s*[।./\-]\s*(?P<day>\d{1,2})"
    r"(?:\s*[।./\-]\s*(?P<weekday>[1-7]))?"
)


@dataclass
class BSDateResult:
    """Parsed and validated Bikram Sambat date."""

    raw: str
    year: Optional[int]
    month: Optional[int]
    day: Optional[int]
    weekday: Optional[int] = None
    norm: Optional[str] = None
    is_valid: bool = False
    is_future: bool = False
    error_reason: Optional[str] = None


def approx_bs_to_ad(year: int, month: int, day: int) -> dt.date:
    """Approximate BS -> AD conversion (BS is ~56 years, 8 months, 17 days ahead of AD).

    Used for future-date sanity checking when exact lookup isn't required.
    """
    # Anchor: 2080-01-01 BS == 2023-04-14 AD
    # Approximate year offset from 2080-01-01
    anchor_ad = dt.date(2023, 4, 14)
    delta_years = year - 2080
    # Approximate 365.2425 days/year and ~30.44 days/month
    approx_days = round(delta_years * 365.2425) + (month - 1) * 30 + (day - 1)
    return anchor_ad + dt.timedelta(days=approx_days)


def current_bs_approx(today: Optional[dt.date] = None) -> Tuple[int, int, int]:
    """Return approximate current (year, month, day) in BS."""
    today = today or dt.date.today()
    anchor_ad = dt.date(2023, 4, 14)  # 2080-01-01 BS
    days_since = (today - anchor_ad).days
    bs_year = 2080 + int(days_since // 365.2425)
    rem_days = max(0, int(days_since % 365.2425))
    bs_month = min(12, (rem_days // 30) + 1)
    bs_day = min(31, (rem_days % 30) + 1)
    return bs_year, bs_month, bs_day


def parse_and_validate_bs_date(
    raw_date: str,
    min_year: int = 1990,
    max_year: int = 2100,
    today: Optional[dt.date] = None,
) -> BSDateResult:
    """Parse a BS date string (Devanagari or ASCII digits) and validate calendar & bounds."""
    raw_nfc = normalize_nfc(raw_date or "").strip()
    if not raw_nfc:
        return BSDateResult(
            raw=raw_nfc,
            year=None,
            month=None,
            day=None,
            is_valid=False,
            error_reason="empty date",
        )

    ascii_date = devanagari_to_ascii_digits(raw_nfc)
    m = BS_DATE_RE.search(ascii_date)
    if not m:
        return BSDateResult(
            raw=raw_nfc,
            year=None,
            month=None,
            day=None,
            is_valid=False,
            error_reason=f"unparseable BS date format: {raw_nfc}",
        )

    year = int(m.group("year"))
    month = int(m.group("month"))
    day = int(m.group("day"))
    weekday = int(m.group("weekday")) if m.group("weekday") else None

    if not (min_year <= year <= max_year):
        return BSDateResult(
            raw=raw_nfc,
            year=year,
            month=month,
            day=day,
            weekday=weekday,
            is_valid=False,
            error_reason=f"BS year {year} outside [{min_year}, {max_year}]",
        )

    if not (1 <= month <= 12):
        return BSDateResult(
            raw=raw_nfc,
            year=year,
            month=month,
            day=day,
            weekday=weekday,
            is_valid=False,
            error_reason=f"BS month {month} not in 1..12",
        )

    if year in BS_MONTH_DAYS:
        max_days = BS_MONTH_DAYS[year][month - 1]
    else:
        max_days = BS_MONTH_MAX_BOUNDS[month]

    if not (1 <= day <= max_days):
        return BSDateResult(
            raw=raw_nfc,
            year=year,
            month=month,
            day=day,
            weekday=weekday,
            is_valid=False,
            error_reason=f"BS day {day} invalid for {year}-{month:02d} (max {max_days})",
        )

    today_ad = today or dt.date.today()
    approx_ad = approx_bs_to_ad(year, month, day)
    # Allow small 5-day tolerance for approximate BS->AD conversion
    is_future = approx_ad > (today_ad + dt.timedelta(days=5))
    norm = f"{year:04d}-{month:02d}-{day:02d}"

    return BSDateResult(
        raw=raw_nfc,
        year=year,
        month=month,
        day=day,
        weekday=weekday,
        norm=norm,
        is_valid=True,
        is_future=is_future,
        error_reason="decision date is in the future" if is_future else None,
    )
