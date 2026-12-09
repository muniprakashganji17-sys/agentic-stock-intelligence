"""Shared helpers for the document export and the signal agent: time rules and JSONL files.

The look-ahead rule lives here (`assign_trading_date`) so the document export and the signal
agent always agree on which trading day a document may be used. It is the same rule the data
agent applies to filings and news (`effective_date`): the forecast is made at the 4 pm New York
close, so anything published at or after the close counts from the next trading day.
"""
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

import config

MARKET_TZ = "America/New_York"


def to_utc_iso(value) -> str:
    """Any timestamp -> '2025-03-14T21:00:00Z' (UTC). Naive times are treated as UTC."""
    ts = pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def assign_trading_date(published_utc, trading_days: pd.DatetimeIndex, close_hour: int = 16):
    """The first trading day whose close-time forecast may use this document.

    - Published before 4 PM US Eastern on a trading day -> that same day.
    - Published at/after 4 PM, on a weekend or on a holiday -> next trading day.
    Returns pd.NaT if there is no later trading day in our price data.
    """
    ts = pd.Timestamp(published_utc)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    et = ts.tz_convert(MARKET_TZ)
    day = et.tz_localize(None).normalize()
    if et.hour >= close_hour:
        day = day + pd.Timedelta(days=1)
    pos = trading_days.searchsorted(day)
    if pos >= len(trading_days):
        return pd.NaT
    return trading_days[pos]


def load_trading_days():
    """Trading days from the data agent's prices table (None if it has not been built yet)."""
    path = os.path.join(config.PROCESSED_DIR, "prices.parquet")
    if not os.path.exists(path):
        return None
    dates = pd.read_parquet(path, columns=["Date"])["Date"]
    return pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))


def stable_id(prefix: str, *parts) -> str:
    raw = "|".join(str(p) for p in parts)
    return f"{prefix}_{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:16]}"


def write_jsonl(path, records, mode: str = "w") -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, mode, encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path) -> list:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
