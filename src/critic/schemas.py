"""Contracts owned by the critic agent and persisted in forecast runs."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Decision(str, Enum):
    APPROVE = "approve"
    ADJUST = "adjust"
    REJECT = "reject"


class ReasonCode(str, Enum):
    EVIDENCE_AFTER_ASOF = "EVIDENCE_AFTER_ASOF"
    BAD_CITATION = "BAD_CITATION"
    STALE_PRICE = "STALE_PRICE"
    STALE_MACRO = "STALE_MACRO"
    VERSION_MISMATCH = "VERSION_MISMATCH"
    BAD_CALENDAR = "BAD_CALENDAR"
    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"
    MISSING_INPUT = "MISSING_INPUT"
    CRITIC_ERROR = "CRITIC_ERROR"
    LOW_EVIDENCE = "LOW_EVIDENCE"
    HIGH_CONFLICT = "HIGH_CONFLICT"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    EVENT_IN_HORIZON = "EVENT_IN_HORIZON"
    HIGH_VIX = "HIGH_VIX"
    LOW_LIQUIDITY = "LOW_LIQUIDITY"
    GAP_RISK = "GAP_RISK"
    SENTIMENT_PRICE_CONFLICT = "SENTIMENT_PRICE_CONFLICT"
    DUPLICATE_EVIDENCE = "DUPLICATE_EVIDENCE"
    THIN_EVIDENCE = "THIN_EVIDENCE"
    ONE_SIDED_EVIDENCE = "ONE_SIDED_EVIDENCE"
    MODEL_DISAGREE = "MODEL_DISAGREE"
    OOD_FEATURES = "OOD_FEATURES"
    NOT_SUPPORTED = "NOT_SUPPORTED"
    EVIDENCE_UNCLEAR = "EVIDENCE_UNCLEAR"


@dataclass(frozen=True)
class CriticCheck:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class CriticScores:
    evidence_score: float = 0.0
    conflict_score: float = 0.0
    confidence_score: float = 0.0
    components: dict[str, float] = field(default_factory=dict)


@dataclass
class CriticReview:
    """Auditable critic output stored with every forecast run."""

    decision: Decision
    notes: list[str] = field(default_factory=list)
    adjusted_probability_up: float | None = None
    adjusted_volatility: float | None = None
    risk_flags: list[str] = field(default_factory=list)
    direction_decision: Decision | None = None
    volatility_decision: Decision | None = None
    reason_codes: list[ReasonCode] = field(default_factory=list)
    scores: CriticScores = field(default_factory=CriticScores)
    checks: list[CriticCheck] = field(default_factory=list)
    original: dict[str, float] = field(default_factory=dict)
    adjusted: dict[str, float] | None = None
    challenged_evidence_ids: list[str] = field(default_factory=list)
    critic_version: str = "v1"
    thresholds_version: str = "v1"
    llm_model: str | None = None
