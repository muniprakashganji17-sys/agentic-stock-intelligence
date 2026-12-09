import json

import pandas as pd
import pytest
from pydantic import ValidationError

from src.signals.aggregate import build_daily_features
from src.signals.evaluate import to_class
from src.signals.extract import finbert_sentiment, focus_text, llm_signal, rule_based
from src.signals.schema import LLMSignal

DOC = {"company_name": "Apple Inc.", "ticker": "AAPL", "document_type": "8-K", "title": "t",
       "source_type": "sec", "full_text": "Cover page boilerplate. Item 2.02 Results of Operations. Apple reported revenue."}
GOOD = json.dumps({"event_type": "earnings", "surprise": "low", "risk_flags": ["none"],
                   "confidence": 0.8, "evidence_quote": "Apple reported revenue."})


def test_llm_schema_cleans_flags():
    s = LLMSignal(event_type="other", surprise="none", risk_flags=["none", "litigation"],
                  confidence=0.5, evidence_quote="q")
    assert s.risk_flags == ["litigation"]


def test_llm_schema_rejects_bad_event():
    with pytest.raises(ValidationError):
        LLMSignal(event_type="nonsense", surprise="none", risk_flags=["none"], confidence=0.5, evidence_quote="")


def test_llm_retries_then_succeeds():
    calls = {"n": 0}

    def fake(prompt, model, host):
        calls["n"] += 1
        return "not json" if calls["n"] == 1 else GOOD

    assert llm_signal(DOC, caller=fake).event_type == "earnings"
    assert calls["n"] == 2


def test_llm_gives_up_after_retries():
    with pytest.raises(RuntimeError):
        llm_signal(DOC, caller=lambda *a: "garbage", retries=1)


def test_focus_text_skips_boilerplate():
    assert focus_text(DOC).startswith("Item 2.02")


def test_rules():
    r = rule_based("Company hit by antitrust investigation and lawsuit")
    assert r["event_type"] == "legal_regulatory"
    assert "litigation" in r["risk_flags"] and "regulatory" in r["risk_flags"]
    assert rule_based("nothing special here")["risk_flags"] == ["none"]


def test_finbert_sentiment_is_positive_minus_negative():
    class Fake:                     # same output order as sentiment.FinBert: positive, negative, neutral
        def predict_proba(self, texts, max_len, batch_size):
            return [[0.7, 0.1, 0.2], [0.1, 0.6, 0.3]]

    assert finbert_sentiment(Fake(), ["a", "b"]) == [0.6, -0.5]


def test_to_class():
    assert [to_class(x) for x in (0.9, 0.0, -0.5)] == [1, 0, -1]


def test_daily_features_fills_gaps_and_aggregates():
    days = pd.bdate_range("2025-01-06", "2025-01-10")
    sig = pd.DataFrame([
        dict(document_id="1", ticker="AAPL", trading_date="2025-01-07", source_type="sec",
             sentiment=0.6, event_type="earnings", risk_flags=["none"], confidence=0.8),
        dict(document_id="2", ticker="AAPL", trading_date="2025-01-07", source_type="news",
             sentiment=-0.2, event_type="legal_regulatory", risk_flags=["litigation"], confidence=0.4)])
    df = build_daily_features(sig, ["AAPL", "MSFT"], days)
    assert len(df) == 10                                   # 2 tickers x 5 days
    assert {"Ticker", "Date"} <= set(df.columns)           # same join keys as forecasting/features.py
    row = df[(df.Ticker == "AAPL") & (df.Date == pd.Timestamp("2025-01-07"))].iloc[0]
    assert row.n_docs == 2 and row.n_sec == 1 and row.n_news == 1
    assert row.has_earnings == 1 and row.has_legal == 1 and row.n_risk_docs == 1
    assert abs(row.sentiment_mean - 0.2) < 1e-9
    assert df[df.Ticker == "MSFT"]["n_docs"].sum() == 0
    assert df[(df.Ticker == "AAPL") & (df.Date == pd.Timestamp("2025-01-06"))].iloc[0].n_docs == 0


def test_daily_features_with_no_signals():
    df = build_daily_features(pd.DataFrame(), ["AAPL"], pd.bdate_range("2025-01-06", "2025-01-08"))
    assert len(df) == 3 and df["n_docs"].sum() == 0
