"""Data Agent, part 6: the document table the RAG and signal agents read (documents.jsonl).

One record per SEC 8-K filing or news headline, in the shared document contract (see
docs/DATA_CONTRACT.md). It is BUILT FROM the tables the other data-agent parts already wrote,
so nothing is downloaded here:
    filings.parquet + filing_text.parquet  (edgar.py, filing_text.py)  -> SEC documents
    news.parquet                           (news.py)                   -> news documents

Run from the project root, e.g.:
    from src.data_agent import documents
    docs = documents.run()

Look-ahead protection: `published_at` is the real UTC time the information became public
(SEC acceptance time, or the time GDELT first saw the article). The trading-day rule
(`src.common.utils.assign_trading_date`) is applied later, by the signal agent. If a filing has
no acceptance time we assume the END of its filing day (after the close), the conservative choice.
"""
import os
import re
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, field_validator

import config
from src.common.utils import stable_id, to_utc_iso, write_jsonl

COMPANY_NAMES = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "NVDA": "NVIDIA Corporation",
    "JPM": "JPMorgan Chase & Co.",
    "XOM": "Exxon Mobil Corporation",
}
MAX_DOC_CHARS = 100_000      # keep at most this much text per document
ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class Document(BaseModel):
    """The document format shared with the RAG pipeline (see docs/DATA_CONTRACT.md)."""
    document_id: str
    ticker: str
    company_name: str
    source_type: Literal["sec", "news"]
    document_type: str            # 8-K, news_article
    title: str
    published_at: str             # UTC, e.g. 2025-03-14T21:00:00Z
    source_url: str = ""
    full_text: str
    accession_number: Optional[str] = None   # SEC filings only

    @field_validator("ticker")
    @classmethod
    def _upper(cls, v):
        return v.strip().upper()

    @field_validator("published_at")
    @classmethod
    def _iso(cls, v):
        if not ISO_UTC.match(v):
            raise ValueError(f"published_at must look like 2025-03-14T21:00:00Z, got {v!r}")
        return v

    @field_validator("full_text", "title")
    @classmethod
    def _not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("title and full_text must not be empty")
        return v


def _text(value) -> str:
    """A table cell as a string; missing values (NaN/None) become ''."""
    return value if isinstance(value, str) else ""


def _filing_published_at(accepted_utc, filing_date) -> str:
    """SEC acceptance time (UTC) if known, else the end of the filing day (conservative)."""
    if isinstance(accepted_utc, str) and accepted_utc.strip():
        return to_utc_iso(accepted_utc)
    day = pd.Timestamp(filing_date).normalize()
    return to_utc_iso(day + pd.Timedelta(hours=23, minutes=59))


def filing_documents(filing_text: pd.DataFrame, filings: pd.DataFrame):
    """8-K rows -> (list of Document dicts, number of rows skipped)."""
    accepted = filings[["accession", "accepted_utc"]].drop_duplicates("accession")
    df = filing_text.merge(accepted, on="accession", how="left")
    docs, skipped = [], 0
    for r in df.itertuples(index=False):
        if _text(r.error):                                   # the text download failed
            skipped += 1
            continue
        text = "\n\n".join(t.strip() for t in (_text(r.main_text), _text(r.exhibit_text)) if t.strip())
        if not text:
            skipped += 1
            continue
        company = COMPANY_NAMES.get(r.ticker, r.ticker)
        filed = pd.Timestamp(r.filing_date).strftime("%Y-%m-%d")
        title = f"{company} {r.form} filed {filed}"
        if _text(r.items):
            title += f" (items {r.items})"
        try:
            docs.append(Document(
                document_id=f"sec_{r.ticker}_{r.accession}", ticker=r.ticker, company_name=company,
                source_type="sec", document_type=r.form, title=title,
                published_at=_filing_published_at(r.accepted_utc, r.filing_date),
                source_url=_text(r.url), full_text=text[:MAX_DOC_CHARS],
                accession_number=r.accession).model_dump())
        except ValueError:                                   # bad date etc.: skip, do not crash
            skipped += 1
    return docs, skipped


def news_documents(news: pd.DataFrame):
    """News rows -> (list of Document dicts, number of rows skipped). Text = the headline."""
    docs, skipped = [], 0
    for r in news.itertuples(index=False):
        headline = _text(r.headline).strip()
        if not headline:
            skipped += 1
            continue
        company = COMPANY_NAMES.get(r.ticker, r.ticker)
        try:
            docs.append(Document(
                document_id=stable_id("gdelt", r.ticker, r.url), ticker=r.ticker,
                company_name=company, source_type="news", document_type="news_article",
                title=headline, published_at=to_utc_iso(r.seen_utc), source_url=_text(r.url),
                full_text=headline).model_dump())
        except ValueError:
            skipped += 1
    return docs, skipped


def _news_key(d):
    title = re.sub(r"[^a-z0-9]+", " ", d["title"].lower()).strip()
    return (d["ticker"], title, d["published_at"][:10])


def dedupe_documents(docs: list) -> list:
    """Remove repeated IDs, and repeated news headlines on the same day."""
    seen_ids, seen_news, out = set(), set(), []
    for d in docs:
        if d["document_id"] in seen_ids:
            continue
        if d["source_type"] == "news":
            key = _news_key(d)
            if key in seen_news:
                continue
            seen_news.add(key)
        seen_ids.add(d["document_id"])
        out.append(d)
    return out


def make_sample(docs: list, per_group: int = 5, max_chars: int = 8000) -> list:
    """A few evenly spread records per ticker per source (long texts shortened)."""
    sample, groups = [], {}
    for d in docs:
        groups.setdefault((d["ticker"], d["source_type"]), []).append(d)
    for key in sorted(groups):
        g = groups[key]
        idx = np.linspace(0, len(g) - 1, num=min(per_group, len(g))).round().astype(int)
        for i in sorted(set(idx)):
            rec = dict(g[i])
            rec["full_text"] = rec["full_text"][:max_chars]
            sample.append(rec)
    return sample


def _read(name):
    path = os.path.join(config.PROCESSED_DIR, name)
    return pd.read_parquet(path) if os.path.exists(path) else None


def run():
    """Build documents.jsonl (+ a small sample to hand to teammates) from the processed tables."""
    filings, filing_text, news = _read("filings.parquet"), _read("filing_text.parquet"), _read("news.parquet")
    have_sec = filings is not None and filing_text is not None
    if not have_sec and news is None:
        raise FileNotFoundError(
            "Nothing to export. Run the data agent first: edgar.run(), filing_text.run() and/or news.run().")

    docs, skipped = [], 0
    if have_sec:
        d, s = filing_documents(filing_text, filings)
        docs += d
        skipped += s
    else:
        print("  filings.parquet / filing_text.parquet not found: exporting news only")
    if news is not None:
        d, s = news_documents(news)
        docs += d
        skipped += s
    else:
        print("  news.parquet not found: exporting SEC filings only")

    docs = dedupe_documents(sorted(docs, key=lambda d: d["published_at"]))
    out = os.path.join(config.PROCESSED_DIR, "documents.jsonl")
    n = write_jsonl(out, docs)
    write_jsonl(os.path.join(config.PROCESSED_DIR, "documents_sample.jsonl"), make_sample(docs))

    counts = pd.DataFrame(docs).groupby(["ticker", "source_type"]).size().unstack(fill_value=0) if docs else None
    if counts is not None:
        print(counts)
    print(f"Skipped {skipped} rows (failed download, empty text or bad date)")
    print(f"Saved {n} documents to {out}")
    print(f"Sample to share with the team: {os.path.join(config.PROCESSED_DIR, 'documents_sample.jsonl')}")
    return docs
