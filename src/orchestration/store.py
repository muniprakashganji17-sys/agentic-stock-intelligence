"""Append-only JSONL run ledger for the dashboard and backtests."""
from __future__ import annotations

import json
from pathlib import Path

from src.orchestration.schemas import ForecastRun


class RunStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, run: ForecastRun) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(run.to_dict(), separators=(",", ":")) + "\n")
