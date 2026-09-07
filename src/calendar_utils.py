"""
NYSE trading-calendar helpers (market-holiday aware).

An earlier version of this module only excluded weekends, which fixed the
most common case (every multi-day forecast spans at least one weekend) but
still treated market holidays — Thanksgiving, Christmas, New Year's Day,
etc. — as ordinary trading days. This version uses `pandas_market_calendars`
to check against the actual NYSE trading calendar, so those holidays are
now excluded too.

`pandas_market_calendars` computes holiday schedules algorithmically from
bundled rules (e.g. "4th Thursday of November" for Thanksgiving) — it does
not make a network call at runtime, so this doesn't add a live dependency
on any external service beyond the existing Yahoo Finance data fetch.

Scope / assumption (documented, not silently assumed away): this always
checks against the NYSE calendar regardless of which ticker was entered.
That's correct for US-listed equities and US-listed ADRs (e.g. INFY, which
trades on the NYSE even though Infosys itself is India-based) — the
common case for this app — but would be wrong for a ticker that only
trades on a foreign exchange with a different holiday schedule. Per-ticker
exchange detection is a reasonable future improvement, out of scope here.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal

_CALENDAR = mcal.get_calendar("NYSE")
_MARKET_TZ = ZoneInfo("America/New_York")

# Comfortably covers the longest plausible run of consecutive non-trading
# days (weekend + holiday combinations top out around 4 days in practice).
_SEARCH_WINDOW_DAYS = 10


def now_in_market_tz() -> datetime:
    """Current date/time in the exchange's own timezone (America/New_York
    for NYSE), not the server's local timezone.

    This matters because widget defaults like "today" / "current time" used
    `datetime.now()` / `pd.Timestamp.today()`, which reflect wherever the
    Streamlit server process happens to be running -- commonly UTC on cloud
    hosts. Confirmed concretely in this project's own dev environment: at a
    moment when it was 15:04 in New York, a UTC-based server's naive "now"
    read 19:04 -- a 4-hour discrepancy that would show up as a default
    "Intraday time" implying the market had already closed for the day when
    it was, in reality, still open. yfinance itself already returns
    intraday timestamps localized to the exchange timezone (confirmed via
    its source, not assumed) -- this makes the UI's own "now" default
    consistent with that.
    """
    return datetime.now(_MARKET_TZ)


def _valid_days(start, end) -> pd.DatetimeIndex:
    """NYSE trading days in [start, end], inclusive, tz-naive and normalized."""
    days = _CALENDAR.valid_days(start_date=start, end_date=end)
    return days.tz_localize(None).normalize()


def is_trading_day(date) -> bool:
    """True if `date` is an NYSE trading day (i.e. not a weekend or holiday)."""
    date = pd.Timestamp(date).normalize()
    return len(_valid_days(date, date)) > 0


def previous_trading_day(date) -> pd.Timestamp:
    """Round a date back to the most recent NYSE trading day on or before it.

    If `date` is already a trading day, it is returned unchanged.
    """
    date = pd.Timestamp(date).normalize()
    days = _valid_days(date - pd.Timedelta(days=_SEARCH_WINDOW_DAYS), date)
    if len(days) == 0:
        raise ValueError(
            f"No NYSE trading day found in the {_SEARCH_WINDOW_DAYS} days before {date.date()}."
        )
    return days[-1]


def next_trading_day(date) -> pd.Timestamp:
    """Return the next NYSE trading day strictly after `date`."""
    date = pd.Timestamp(date).normalize()
    days = _valid_days(date + pd.Timedelta(days=1), date + pd.Timedelta(days=_SEARCH_WINDOW_DAYS))
    if len(days) == 0:
        raise ValueError(
            f"No NYSE trading day found in the {_SEARCH_WINDOW_DAYS} days after {date.date()}."
        )
    return days[0]


def next_or_same_trading_day(date) -> pd.Timestamp:
    """Return `date` itself if it's already an NYSE trading day, otherwise
    the next valid trading day after it.

    This is the correct adjustment for a FUTURE-LOOKING request that lands
    on a non-trading day — e.g. the default "predict for tomorrow" landing
    on a Saturday should resolve to the following Monday, not backward to
    Friday. Using `previous_trading_day` for a future-looking request would
    silently convert an intended forecast into a historical query for a day
    that's already happened. `previous_trading_day` remains correct for
    genuinely historical ("as of this past date") requests. See app.py for
    the direction-aware dispatch between the two.
    """
    date = pd.Timestamp(date).normalize()
    if is_trading_day(date):
        return date
    return next_trading_day(date - pd.Timedelta(days=1))


def trading_days_between(start, end) -> int:
    """Number of NYSE trading days strictly after `start`, up to and including `end`.

    Assumes `start` is itself a trading day (true in practice: it's always
    the last real trading day present in the fetched data). If `end` is on
    or before `start`, returns 0.
    """
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    if end <= start:
        return 0
    days = _valid_days(start, end)
    return int((days > start).sum())
