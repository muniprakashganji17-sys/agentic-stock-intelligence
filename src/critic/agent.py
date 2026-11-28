"""Deterministic v1 critic agent used by forecast orchestration."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from src.critic.schemas import CriticCheck, CriticReview, CriticScores, Decision, ReasonCode
from src.orchestration.guards import validate_evidence, validate_forecast, validate_signals
from src.orchestration.schemas import Evidence, Forecast, ForecastRequest, SignalSet


class CriticStage(Protocol):
    def __call__(self, request: ForecastRequest, evidence: list[Evidence], signals: SignalSet,
                 forecast: Forecast) -> CriticReview: ...


@dataclass(frozen=True)
class CriticConfig:
    """Frozen v1 thresholds and caps; tune on validation data once."""

    evidence_reject: float = 0.25
    conflict_reject: float = 0.70
    confidence_reject: float = 0.20
    evidence_adjust: float = 0.50
    conflict_adjust: float = 0.40
    confidence_adjust: float = 0.45
    uncertainty_adjust: float = 0.35
    maximum_probability_shift: float = 0.15
    maximum_volatility_widening: float = 0.50
    neutral_probability_band: float = 0.05
    version: str = "v1"


class CriticAgent:
    """Reviews one pipeline forecast without creating a new forecast."""

    def __init__(self, config: CriticConfig = CriticConfig()):
        self.config = config

    def __call__(self, request: ForecastRequest, evidence: list[Evidence], signals: SignalSet,
                 forecast: Forecast) -> CriticReview:
        checks, reasons = _integrity_checks(request, evidence, signals, forecast)
        scores = _scores(evidence, signals, forecast)
        risk_flags, risk_reasons = _risk_flags(signals, evidence, forecast)
        reasons.extend(risk_reasons)
        if scores.evidence_score < self.config.evidence_adjust:
            reasons.append(ReasonCode.LOW_EVIDENCE)
        if scores.conflict_score > self.config.conflict_adjust:
            reasons.append(ReasonCode.HIGH_CONFLICT)
        if scores.confidence_score < self.config.confidence_adjust:
            reasons.append(ReasonCode.LOW_CONFIDENCE)
        hard_failure = any(not check.passed for check in checks)
        direction = _direction_decision(hard_failure, scores, risk_reasons, self.config)
        volatility = _volatility_decision(hard_failure, scores, risk_reasons, forecast, self.config)
        decision = _more_severe(direction, volatility)
        original = {"prob_up": forecast.probability_up, "volatility": forecast.volatility}
        probability = volatility_value = None
        adjusted = None
        if decision is Decision.ADJUST:
            probability = _shrink_probability(forecast.probability_up, scores, self.config)
            volatility_value = _widen_volatility(forecast.volatility, risk_reasons, self.config)
            adjusted = {"prob_up": probability, "volatility": volatility_value}
        return CriticReview(
            decision=decision, direction_decision=direction, volatility_decision=volatility,
            notes=_notes(decision, reasons, scores), adjusted_probability_up=probability,
            adjusted_volatility=volatility_value, risk_flags=_unique(risk_flags),
            reason_codes=_unique(reasons), scores=scores, checks=checks, original=original,
            adjusted=adjusted, thresholds_version=self.config.version,
        )

    def apply(self, forecast: Forecast, review: CriticReview) -> Forecast:
        """Apply only the bounded changes authorised by an adjust verdict."""
        if review.decision is not Decision.ADJUST:
            return forecast
        if review.direction_decision is Decision.ADJUST and review.adjusted_probability_up is not None:
            forecast.probability_up = review.adjusted_probability_up
            if abs(forecast.probability_up - 0.5) <= self.config.neutral_probability_band:
                forecast.direction = "flat"
        if review.volatility_decision is Decision.ADJUST and review.adjusted_volatility is not None:
            forecast.volatility = review.adjusted_volatility
        validate_forecast(forecast)
        return forecast

    def error_review(self, exc: Exception) -> CriticReview:
        return CriticReview(
            Decision.REJECT, direction_decision=Decision.REJECT, volatility_decision=Decision.REJECT,
            notes=[f"Critic error: {type(exc).__name__}: {exc}"],
            reason_codes=[ReasonCode.CRITIC_ERROR],
            checks=[CriticCheck("critic_execution", False, f"{type(exc).__name__}: {exc}")],
        )


def _integrity_checks(request: ForecastRequest, evidence: list[Evidence], signals: SignalSet,
                      forecast: Forecast) -> tuple[list[CriticCheck], list[ReasonCode]]:
    checks, reasons = [], []
    checks.append(_guard_check("evidence_after_asof", lambda: validate_evidence(evidence, request), ReasonCode.EVIDENCE_AFTER_ASOF, reasons))
    checks.append(_guard_check("citation_integrity", lambda: validate_signals(signals, evidence), ReasonCode.BAD_CITATION, reasons))
    checks.append(_guard_check("output_bounds", lambda: validate_forecast(forecast), ReasonCode.OUT_OF_BOUNDS, reasons))
    return checks, reasons


def _guard_check(name: str, validator: Callable[[], None], code: ReasonCode,
                 reasons: list[ReasonCode]) -> CriticCheck:
    try:
        validator()
    except (TypeError, ValueError) as exc:
        reasons.append(code)
        return CriticCheck(name, False, str(exc))
    return CriticCheck(name, True)


def _scores(evidence: list[Evidence], signals: SignalSet, forecast: Forecast) -> CriticScores:
    sources = {item.source_id or item.source_url or item.chunk_id for item in evidence}
    source_score = min(len(sources) / 3, 1.0)
    similarities = [item.similarity for item in evidence if item.similarity is not None]
    similarity_score = min(max(sum(similarities) / len(similarities), 0.0), 1.0) if similarities else 0.5
    cited = len(set(signals.evidence_ids) & {item.chunk_id for item in evidence}) / len(evidence) if evidence else 0.0
    type_score = min(len({item.doc_type for item in evidence if item.doc_type}) / 2, 1.0)
    evidence_score = round(0.35 * source_score + 0.30 * similarity_score + 0.20 * cited + 0.15 * type_score, 4)
    direction_sign = {"up": 1, "down": -1, "flat": 0}.get(forecast.direction, 0)
    sentiment_conflict = float(direction_sign != 0 and signals.sentiment is not None and signals.sentiment * direction_sign < 0)
    flagged_conflict = float("conflicting_signals" in {flag.lower() for flag in signals.risk_flags})
    conflict_score = round(max(sentiment_conflict, flagged_conflict), 4)
    probability_confidence = abs(forecast.probability_up - 0.5) * 2
    signal_confidence = (signals.confidence + 1) / 2 if signals.confidence is not None else 0.5
    uncertainty_confidence = 1 - min(max(forecast.uncertainty or 0.0, 0.0), 1.0)
    confidence_score = round(0.50 * probability_confidence + 0.25 * signal_confidence + 0.25 * uncertainty_confidence, 4)
    return CriticScores(evidence_score, conflict_score, confidence_score, {
        "distinct_source_score": source_score, "similarity_score": similarity_score,
        "citation_coverage": cited, "source_type_mix": type_score,
        "sentiment_direction_conflict": sentiment_conflict, "flagged_conflict": flagged_conflict,
        "probability_confidence": probability_confidence, "signal_confidence": signal_confidence,
        "uncertainty_confidence": uncertainty_confidence,
    })


def _risk_flags(signals: SignalSet, evidence: list[Evidence], forecast: Forecast) -> tuple[list[str], list[ReasonCode]]:
    flags, reasons = list(signals.risk_flags), []
    if signals.event_types or any(item.doc_type in {"8-K", "10-Q", "10-K"} for item in evidence):
        flags.append("event_in_horizon")
        reasons.append(ReasonCode.EVENT_IN_HORIZON)
    if len({item.source_id or item.source_url or item.chunk_id for item in evidence}) <= 1:
        flags.append("thin_evidence")
        reasons.append(ReasonCode.THIN_EVIDENCE)
    if forecast.uncertainty is not None and forecast.uncertainty > 0.35:
        flags.append("high_uncertainty")
    return flags, reasons


def _direction_decision(hard_failure: bool, scores: CriticScores, risks: list[ReasonCode], config: CriticConfig) -> Decision:
    if hard_failure or scores.evidence_score < config.evidence_reject or scores.conflict_score > config.conflict_reject or scores.confidence_score < config.confidence_reject:
        return Decision.REJECT
    if risks or scores.evidence_score < config.evidence_adjust or scores.conflict_score > config.conflict_adjust or scores.confidence_score < config.confidence_adjust:
        return Decision.ADJUST
    return Decision.APPROVE


def _volatility_decision(hard_failure: bool, scores: CriticScores, risks: list[ReasonCode],
                         forecast: Forecast, config: CriticConfig) -> Decision:
    if hard_failure or scores.confidence_score < config.confidence_reject:
        return Decision.REJECT
    if risks or scores.confidence_score < config.confidence_adjust or (forecast.uncertainty is not None and forecast.uncertainty > config.uncertainty_adjust):
        return Decision.ADJUST
    return Decision.APPROVE


def _more_severe(left: Decision, right: Decision) -> Decision:
    return max((left, right), key={Decision.APPROVE: 0, Decision.ADJUST: 1, Decision.REJECT: 2}.get)


def _shrink_probability(probability: float, scores: CriticScores, config: CriticConfig) -> float:
    pressure = (1 - scores.evidence_score + scores.conflict_score + 1 - scores.confidence_score) / 3
    shift = min(abs(probability - 0.5) * pressure, config.maximum_probability_shift)
    return round(probability - shift if probability > 0.5 else probability + shift, 6)


def _widen_volatility(volatility: float, risks: list[ReasonCode], config: CriticConfig) -> float:
    return round(volatility * (1 + min(0.10 * max(1, len(risks)), config.maximum_volatility_widening)), 6)


def _notes(decision: Decision, reasons: list[ReasonCode], scores: CriticScores) -> list[str]:
    summary = f"Critic {decision.value}: evidence={scores.evidence_score:.2f}, conflict={scores.conflict_score:.2f}, confidence={scores.confidence_score:.2f}."
    return [summary, *[code.value.replace("_", " ").lower() for code in _unique(reasons)]]


def _unique(values: list) -> list:
    return list(dict.fromkeys(values))
