"""The deterministic control plane for retrieval, prediction, critic review, and audit."""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from src.critic import CriticAgent, Decision
from src.orchestration.guards import (
    validate_evidence,
    validate_forecast,
    validate_request,
    validate_signals,
)
from src.orchestration.schemas import Evidence, Forecast, ForecastRequest, ForecastRun, SignalSet, new_run
from src.orchestration.store import RunStore


class RetrieverStage(Protocol):
    def __call__(self, request: ForecastRequest) -> list[Evidence]: ...


class SignalStage(Protocol):
    def __call__(self, request: ForecastRequest, evidence: list[Evidence]) -> SignalSet: ...


class ForecastStage(Protocol):
    def __call__(self, request: ForecastRequest, market_features: dict[str, float], signals: SignalSet) -> Forecast: ...


class ForecastOrchestrator:
    """Composes data, signal, forecast, and critic agents into one run."""

    def __init__(self, retrieve: RetrieverStage, extract_signals: SignalStage,
                 forecast: ForecastStage, market_context: Callable[[ForecastRequest], dict[str, float]],
                 critic: CriticAgent | None = None, store: RunStore | None = None):
        self.retrieve, self.extract_signals = retrieve, extract_signals
        self.forecast, self.market_context = forecast, market_context
        self.critic = critic or CriticAgent()
        self.store = store

    def run(self, request: ForecastRequest) -> ForecastRun:
        run = new_run(request)
        try:
            validate_request(request)
            run.market_features = self.market_context(request)
            run.evidence = self.retrieve(request)
            validate_evidence(run.evidence, request)
            run.signals = self.extract_signals(request, run.evidence)
            validate_signals(run.signals, run.evidence)
            run.forecast = self.forecast(request, run.market_features, run.signals)
            validate_forecast(run.forecast)
            try:
                run.critic = self.critic(request, run.evidence, run.signals, run.forecast)
            except Exception as exc:
                run.critic = self.critic.error_review(exc)
            if run.critic.decision is Decision.ADJUST:
                run.forecast = self.critic.apply(run.forecast, run.critic)
            run.status = "approved" if run.critic.decision is Decision.APPROVE else run.critic.decision.value
        except Exception as exc:
            run.status, run.error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            if self.store:
                self.store.append(run)
        return run
