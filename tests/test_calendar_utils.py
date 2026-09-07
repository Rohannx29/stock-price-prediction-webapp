from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.calendar_utils import (
    is_trading_day,
    next_or_same_trading_day,
    next_trading_day,
    now_in_market_tz,
    previous_trading_day,
    trading_days_between,
)


def test_is_trading_day_ordinary_weekday():
    assert is_trading_day("2024-01-05")  # Friday, ordinary trading day


def test_is_trading_day_weekend_false():
    assert not is_trading_day("2024-01-06")  # Saturday
    assert not is_trading_day("2024-01-07")  # Sunday


def test_is_trading_day_new_years_day_false():
    assert not is_trading_day("2024-01-01")  # New Year's Day (market holiday)


def test_is_trading_day_mlk_day_false():
    assert not is_trading_day("2024-01-15")  # MLK Day (market holiday)


def test_is_trading_day_thanksgiving_false():
    assert not is_trading_day("2024-11-28")  # Thanksgiving (market holiday)


def test_is_trading_day_day_after_thanksgiving_true():
    # Shortened session, but still officially open -- this app only cares
    # about full closures, not session length.
    assert is_trading_day("2024-11-29")


def test_previous_trading_day_noop_on_ordinary_weekday():
    result = previous_trading_day("2024-01-05")  # Friday
    assert result == pd.Timestamp("2024-01-05")


def test_previous_trading_day_rolls_back_over_weekend():
    result = previous_trading_day("2024-01-06")  # Saturday
    assert result == pd.Timestamp("2024-01-05")  # preceding Friday


def test_previous_trading_day_rolls_back_over_holiday():
    result = previous_trading_day("2024-01-01")  # New Year's Day
    assert result == pd.Timestamp("2023-12-29")  # preceding Friday (Dec 30/31 are weekend)


def test_next_trading_day_skips_weekend():
    result = next_trading_day("2024-01-05")  # Friday
    assert result == pd.Timestamp("2024-01-08")  # following Monday


def test_next_trading_day_skips_thanksgiving():
    result = next_trading_day("2024-11-27")  # day before Thanksgiving
    assert result == pd.Timestamp("2024-11-29")  # Thanksgiving (28th) skipped


def test_trading_days_between_ordinary_full_week():
    # Friday -> following Friday, no holidays in between = 5 trading days
    result = trading_days_between("2024-01-05", "2024-01-12")
    assert result == 5


def test_trading_days_between_same_day_is_zero():
    assert trading_days_between("2024-01-05", "2024-01-05") == 0


def test_trading_days_between_end_before_start_is_zero():
    assert trading_days_between("2024-01-12", "2024-01-05") == 0


def test_trading_days_between_excludes_thanksgiving():
    # Mon Nov 25 -> Fri Nov 29 2024: Tue, Wed, Fri are trading days;
    # Thu Nov 28 (Thanksgiving) is excluded = 3 trading days.
    result = trading_days_between("2024-11-25", "2024-11-29")
    assert result == 3

    # The old weekend-only implementation would have returned 4 here,
    # since Nov 28 is a weekday. This is the specific behavior the
    # market-calendar upgrade fixes.
    calendar_days_count = (pd.Timestamp("2024-11-29") - pd.Timestamp("2024-11-25")).days
    assert calendar_days_count != result


# ---------------- now_in_market_tz ----------------

def test_now_in_market_tz_is_timezone_aware_and_eastern():
    now = now_in_market_tz()
    assert now.tzinfo is not None
    assert now.tzinfo == ZoneInfo("America/New_York")


def test_now_in_market_tz_matches_direct_conversion_within_tolerance():
    """Confirms this doesn't just return naive server-local time relabeled
    as Eastern -- it must actually equal a fresh direct conversion, not
    merely have the right tzinfo attached to the wrong wall-clock value."""
    now = now_in_market_tz()
    reference = datetime.now(ZoneInfo("America/New_York"))
    assert abs((now - reference).total_seconds()) < 5


def test_now_in_market_tz_differs_from_naive_now_when_server_is_not_eastern():
    """Regression test for the specific bug found during development: this
    sandbox runs UTC, where naive datetime.now() reads several hours ahead
    of the real Eastern time. If the test environment happens to already be
    US/Eastern, this is skipped rather than asserting a false failure."""
    import time as _time

    if _time.tzname[0] not in ("UTC", "GMT"):
        pytest.skip("Test environment is not UTC; cannot demonstrate the discrepancy here.")

    naive_now = datetime.now()
    market_now = now_in_market_tz().replace(tzinfo=None)
    # Eastern is always at least 4 hours behind UTC (EDT) and at most 5 (EST)
    diff_hours = abs((naive_now - market_now).total_seconds()) / 3600
    assert 3.5 < diff_hours < 5.5


# ---------------- next_or_same_trading_day ----------------

def test_next_or_same_trading_day_noop_on_trading_day():
    friday = pd.Timestamp("2024-01-05")
    assert next_or_same_trading_day(friday) == friday


def test_next_or_same_trading_day_friday_saturday_resolves_forward_to_monday():
    """The specific failure mode this fixes: a future-looking request for
    Saturday must resolve FORWARD to the following Monday, not backward to
    Friday. Backward resolution would silently convert an intended future
    forecast into a historical query for a day that already happened."""
    saturday = pd.Timestamp("2024-01-06")
    result = next_or_same_trading_day(saturday)
    assert result == pd.Timestamp("2024-01-08")  # the following Monday
    assert result != pd.Timestamp("2024-01-05")  # must NOT snap back to Friday


def test_next_or_same_trading_day_sunday_resolves_forward_to_monday():
    sunday = pd.Timestamp("2024-01-07")
    assert next_or_same_trading_day(sunday) == pd.Timestamp("2024-01-08")


def test_next_or_same_trading_day_holiday_resolves_forward():
    new_years_monday = pd.Timestamp("2024-01-01")  # NYSE holiday, falls on a Monday
    result = next_or_same_trading_day(new_years_monday)
    assert result == pd.Timestamp("2024-01-02")  # the following Tuesday
    assert is_trading_day(result)
