"""Invariant checks shared by every orchestration stage."""
from __future__ import annotations

import math

from src.orchestration.schemas import Evidence, Forecast, ForecastRequest, SignalSet


def validate_request(request: ForecastRequest) -> None:
    if not request.ticker or request.ticker != request.ticker.upper():
        raise ValueError("ticker must be a non-empty uppercase symbol")
    if request.horizon not in {"1d", "5d"}:
        raise ValueError("horizon must be '1d' or '5d'")


def validate_evidence(evidence: list[Evidence], request: ForecastRequest) -> None:
    ids = [item.chunk_id for item in evidence]
    if len(ids) != len(set(ids)):
        raise ValueError("retrieval returned duplicate chunk IDs")
    leaked = [item.chunk_id for item in evidence if item.effective_date > request.as_of_date]
    if leaked:
        raise ValueError(f"look-ahead evidence is forbidden: {leaked}")


def validate_signals(signals: SignalSet, evidence: list[Evidence]) -> None:
    available = {item.chunk_id for item in evidence}
    unknown = set(signals.evidence_ids) - available
    if unknown:
        raise ValueError(f"signals cite unretrieved evidence: {sorted(unknown)}")
    for score in (signals.sentiment, signals.confidence):
        if score is not None and (not math.isfinite(score) or score < -1 or score > 1):
            raise ValueError("sentiment and confidence must be finite scores in [-1, 1]")


def validate_forecast(forecast: Forecast) -> None:
    if forecast.direction not in {"up", "down", "flat"}:
        raise ValueError("forecast direction must be up, down, or flat")
    if not 0 <= forecast.probability_up <= 1:
        raise ValueError("probability_up must be in [0, 1]")
    if not math.isfinite(forecast.volatility) or forecast.volatility < 0:
        raise ValueError("volatility must be finite and non-negative")
