from typing import Any
from pydantic import BaseModel, Field, HttpUrl

class SourceDocument(BaseModel):
    document_id: str
    ticker: str
    company_name: str
    source_type: str
    document_type: str
    title: str
    published_at: str
    source_url: str
    full_text: str
    accession_number: str | None = None
    language: str = "en"
    is_synthetic: bool = False

class EvidenceItem(BaseModel):
    citation_id: str
    doc_id: str
    title: str
    published_at: str
    short_quote: str
    source_url: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    is_synthetic: bool = False

class RAGResult(BaseModel):
    ticker: str
    query: str
    as_of_datetime: str
    lookback_days: int
    summary: str
    events: list[dict[str, Any]] = []
    evidence: list[EvidenceItem] = []
    conflicting_evidence: list[dict[str, Any]] = []
    insufficient_evidence: bool
    summarizer: str
    warning: str = "Academic prototype. Not investment advice."
