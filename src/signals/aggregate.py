"""Phase 4.1c (signals): one row per ticker per trading day -> processed/signal_features.parquet

Days with no documents get neutral values (0), so the table has no gaps and joins directly to
the modelling table / prices on (Ticker, Date). Every feature only uses documents available by
that day's 4 pm close (a document counts from its `trading_date`).

Note: this table is not yet wired into forecasting/features.py (which builds its own event
features from chunk sentiment); it is an extra feature group (event type, risk flags, LLM
confidence) for the ablation study.
"""
import os

import pandas as pd

import config
from src.common.utils import load_trading_days, read_jsonl

FEATURE_COLS = ["n_docs", "n_sec", "n_news", "sentiment_mean", "sentiment_min", "sentiment_max",
                "n_risk_docs", "has_earnings", "has_legal", "confidence_mean"]


def build_daily_features(signals: pd.DataFrame, tickers: list, trading_days) -> pd.DataFrame:
    grid = pd.MultiIndex.from_product(
        [list(tickers), pd.DatetimeIndex(trading_days)], names=["Ticker", "Date"]).to_frame(index=False)

    if signals.empty:
        agg = pd.DataFrame(columns=["Ticker", "Date"] + FEATURE_COLS)
    else:
        s = signals.copy()
        s["Ticker"] = s["ticker"].str.upper()
        s["Date"] = pd.to_datetime(s["trading_date"])
        s["has_risk"] = s["risk_flags"].apply(lambda f: int(any(x != "none" for x in f)))
        s["is_earnings"] = (s["event_type"] == "earnings").astype(int)
        s["is_legal"] = (s["event_type"] == "legal_regulatory").astype(int)
        s["is_sec"] = (s["source_type"] == "sec").astype(int)
        s["is_news"] = (s["source_type"] == "news").astype(int)
        agg = s.groupby(["Ticker", "Date"]).agg(
            n_docs=("document_id", "count"), n_sec=("is_sec", "sum"), n_news=("is_news", "sum"),
            sentiment_mean=("sentiment", "mean"), sentiment_min=("sentiment", "min"),
            sentiment_max=("sentiment", "max"), n_risk_docs=("has_risk", "sum"),
            has_earnings=("is_earnings", "max"), has_legal=("is_legal", "max"),
            confidence_mean=("confidence", "mean")).reset_index()

    df = grid.merge(agg, on=["Ticker", "Date"], how="left")
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    g = df.groupby("Ticker")
    df["sentiment_mean_5d"] = g["sentiment_mean"].transform(lambda x: x.rolling(5, min_periods=1).mean())
    df["n_docs_5d"] = g["n_docs"].transform(lambda x: x.rolling(5, min_periods=1).sum())
    return df


def run():
    trading_days = load_trading_days()
    if trading_days is None:
        raise RuntimeError("prices.parquet not found. Run data_agent.prices.run() first.")
    signals = pd.DataFrame(read_jsonl(os.path.join(config.PROCESSED_DIR, "signals.jsonl")))
    df = build_daily_features(signals, config.TICKERS, trading_days)
    path = os.path.join(config.PROCESSED_DIR, "signal_features.parquet")
    df.to_parquet(path, index=False)
    print(f"Saved {len(df)} rows to {path}")
    return df
