"""Phase 4.1b (signals): the structured output of the event-signal agent (see docs/DATA_CONTRACT.md)."""
from typing import List, Literal

from pydantic import BaseModel, Field, field_validator

EventType = Literal["earnings", "guidance", "merger_acquisition", "legal_regulatory",
                    "product", "management_change", "dividend_buyback", "macro", "other"]
RiskFlag = Literal["litigation", "regulatory", "supply_chain", "guidance_cut",
                   "liquidity_debt", "cybersecurity", "geopolitical", "none"]
Surprise = Literal["none", "low", "high"]


class LLMSignal(BaseModel):
    """What the local LLM must return."""
    event_type: EventType
    surprise: Surprise
    risk_flags: List[RiskFlag]
    confidence: float = Field(ge=0, le=1)
    evidence_quote: str

    @field_validator("risk_flags")
    @classmethod
    def _clean_flags(cls, v):
        v = list(dict.fromkeys(v))
        if len(v) > 1 and "none" in v:
            v.remove("none")
        return v or ["none"]

    @field_validator("evidence_quote")
    @classmethod
    def _short(cls, v):
        return v.strip()[:300]


class Signal(LLMSignal):
    """One row of data/processed/signals.jsonl."""
    document_id: str
    ticker: str
    published_at: str
    trading_date: str
    source_type: str
    sentiment: float = Field(ge=-1, le=1)     # FinBERT: P(positive) - P(negative)
    method: Literal["llm", "rules"]
