"""Typed, serialisable contracts for one point-in-time forecast run."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from src.critic.schemas import CriticReview


@dataclass(frozen=True)
class ForecastRequest:
    ticker: str
    as_of_date: date
    horizon: str = "1d"
    run_id: str = field(default_factory=lambda: str(uuid4()))
    data_version: str = "unversioned"
    model_version: str = "unversioned"


@dataclass(frozen=True)
class Evidence:
    chunk_id: str
    effective_date: date
    text: str
    source_url: str | None = None
    source_id: str | None = None
    doc_type: str | None = None
    similarity: float | None = None


@dataclass
class SignalSet:
    sentiment: float | None = None
    event_types: list[str] = field(default_factory=list)
    surprise_level: str | None = None
    risk_flags: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    confidence: float | None = None


@dataclass
class Forecast:
    direction: str
    probability_up: float
    volatility: float
    uncertainty: float | None = None
    feature_contributions: dict[str, float] = field(default_factory=dict)


@dataclass
class ForecastRun:
    request: ForecastRequest
    status: str
    created_at: datetime
    market_features: dict[str, float] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    signals: SignalSet | None = None
    forecast: Forecast | None = None
    critic: "CriticReview | None" = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready representation, including ISO dates and enum values."""
        def normalise(value: Any) -> Any:
            if isinstance(value, (date, datetime)):
                return value.isoformat()
            if isinstance(value, Enum):
                return value.value
            if isinstance(value, dict):
                return {k: normalise(v) for k, v in value.items()}
            if isinstance(value, list):
                return [normalise(v) for v in value]
            return value
        return normalise(asdict(self))


def new_run(request: ForecastRequest) -> ForecastRun:
    return ForecastRun(request=request, status="running", created_at=datetime.now(timezone.utc))
