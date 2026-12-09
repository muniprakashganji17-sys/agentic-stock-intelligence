import pandas as pd

from src.common.utils import assign_trading_date, to_utc_iso

DAYS = pd.bdate_range("2025-01-06", "2025-01-17")   # Mon 6 Jan .. Fri 17 Jan


def d(s):
    return pd.Timestamp(s)


def test_before_close_same_day():
    # 15:00 UTC = 10:00 New York (winter)
    assert assign_trading_date("2025-01-06T15:00:00Z", DAYS) == d("2025-01-06")


def test_after_close_next_day():
    # 22:00 UTC = 17:00 New York
    assert assign_trading_date("2025-01-06T22:00:00Z", DAYS) == d("2025-01-07")


def test_friday_after_close_goes_to_monday():
    assert assign_trading_date("2025-01-10T22:00:00Z", DAYS) == d("2025-01-13")


def test_weekend_goes_to_monday():
    assert assign_trading_date("2025-01-11T15:00:00Z", DAYS) == d("2025-01-13")


def test_after_last_day_is_nat():
    assert pd.isna(assign_trading_date("2025-01-17T22:00:00Z", DAYS))


def test_exactly_at_close_counts_for_next_day():
    # 21:00 UTC = 16:00 New York
    assert assign_trading_date("2025-01-07T21:00:00Z", DAYS) == d("2025-01-08")


def test_summer_time_offset():
    days = pd.bdate_range("2025-07-07", "2025-07-18")
    # 19:59 UTC = 15:59 New York (EDT) -> same day; 20:00 UTC = 16:00 -> next day
    assert assign_trading_date("2025-07-08T19:59:00Z", days) == d("2025-07-08")
    assert assign_trading_date("2025-07-08T20:00:00Z", days) == d("2025-07-09")


def test_holiday_is_skipped_when_calendar_has_a_gap():
    # a market holiday is simply absent from the price calendar -> roll to the next listed day
    days = pd.DatetimeIndex(["2025-01-16", "2025-01-21"])      # 17 Jan open, 20 Jan (MLK) closed in this toy calendar
    assert assign_trading_date("2025-01-16T22:00:00Z", days) == d("2025-01-21")


def test_to_utc_iso():
    assert to_utc_iso("2025-03-14 21:00:00") == "2025-03-14T21:00:00Z"
    assert to_utc_iso("2025-03-14T17:00:00-04:00") == "2025-03-14T21:00:00Z"
