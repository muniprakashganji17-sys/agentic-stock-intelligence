"""Point-in-time forecasting orchestration."""
from src.orchestration.schemas import Evidence, Forecast, ForecastRequest, ForecastRun, SignalSet
from src.orchestration.store import RunStore

__all__ = ["Evidence", "Forecast", "ForecastOrchestrator", "ForecastRequest", "ForecastRun",
           "RunStore", "SignalSet"]


def __getattr__(name: str):
    """Avoid importing the runner while a stage package imports shared guards."""
    if name == "ForecastOrchestrator":
        from src.orchestration.runner import ForecastOrchestrator
        return ForecastOrchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
