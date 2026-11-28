"""Run the orchestration pipeline with deterministic sample inputs.

Notebook usage::

    from run_orchestrator import run_orchestrator
    run = run_orchestrator(ticker="AAPL")
    run.to_dict()

The sample stages keep this smoke run offline. Replace them with real data,
signal, and forecast stages when wiring up a production notebook.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

from src.orchestration.runner import ForecastOrchestrator
from src.orchestration.schemas import Evidence, Forecast, ForecastRequest, SignalSet
from src.orchestration.store import RunStore


def run_orchestrator(
    ticker: str = "AAPL",
    as_of_date: date | None = None,
    ledger_path: str | Path = "data/processed/orchestrator_runs.jsonl",
):
    """Execute one sample forecast and return its ``ForecastRun``.

    The run is also appended to ``ledger_path``. Set it to ``None`` to skip
    persistence (useful for repeated notebook experiments).
    """
    request = ForecastRequest(
        ticker=ticker.upper(),
        as_of_date=as_of_date or date.today(),
    )

    def retrieve(req: ForecastRequest) -> list[Evidence]:
        return [
            Evidence(
                chunk_id=f"{req.ticker}-sample-news",
                effective_date=req.as_of_date,
                text=f"Sample notebook evidence for {req.ticker}; replace with retrieved sources.",
                source_id="notebook-smoke-run",
                doc_type="news",
            )
        ]

    def extract_signals(req: ForecastRequest, evidence: list[Evidence]) -> SignalSet:
        return SignalSet(
            sentiment=0.1,
            event_types=["sample"],
            evidence_ids=[item.chunk_id for item in evidence],
            confidence=0.5,
        )

    def forecast(req: ForecastRequest, market_features: dict[str, float], signals: SignalSet) -> Forecast:
        return Forecast(direction="up", probability_up=0.55, volatility=0.02)

    orchestrator = ForecastOrchestrator(
        retrieve=retrieve,
        extract_signals=extract_signals,
        forecast=forecast,
        market_context=lambda req: {"sample_return": 0.01},
        store=RunStore(ledger_path) if ledger_path is not None else None,
    )
    return orchestrator.run(request)


if __name__ == "__main__":
    result = run_orchestrator()
    print(result.to_dict())
