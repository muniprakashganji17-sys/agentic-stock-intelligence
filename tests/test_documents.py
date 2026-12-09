import pandas as pd
import pytest
from pydantic import ValidationError

from src.data_agent.documents import (Document, dedupe_documents, filing_documents, make_sample,
                                      news_documents)

# fields the RAG pipeline requires (src/rag/validator.py REQUIRED_FIELDS; kept as a literal so this
# test does not import the RAG package)
RAG_REQUIRED = {"document_id", "ticker", "company_name", "source_type", "document_type", "title",
                "published_at", "source_url", "full_text"}


def doc(**kw):
    base = dict(document_id="a", ticker="aapl", company_name="Apple Inc.", source_type="news",
                document_type="news_article", title="Apple beats estimates",
                published_at="2025-03-14T21:00:00Z", source_url="http://x", full_text="text")
    base.update(kw)
    return base


def test_document_valid_and_ticker_uppercased():
    assert Document(**doc()).ticker == "AAPL"


def test_document_rejects_bad_date():
    with pytest.raises(ValidationError):
        Document(**doc(published_at="2025-03-14"))


def test_document_rejects_empty_text():
    with pytest.raises(ValidationError):
        Document(**doc(full_text="  "))


def test_document_covers_the_rag_contract():
    assert RAG_REQUIRED <= set(Document.model_fields)


def test_dedupe_ids_and_same_day_headlines():
    docs = [Document(**doc()).model_dump(),
            Document(**doc()).model_dump(),                                   # same id
            Document(**doc(document_id="b", title="Apple Beats Estimates!")).model_dump(),  # same headline, same day
            Document(**doc(document_id="c", title="Different news")).model_dump()]
    assert [d["document_id"] for d in dedupe_documents(docs)] == ["a", "c"]


def test_sample_is_small_and_truncated():
    docs = [Document(**doc(document_id=str(i), title=f"t{i}", full_text="x" * 20000)).model_dump()
            for i in range(30)]
    s = make_sample(docs, per_group=5, max_chars=100)
    assert len(s) == 5 and all(len(r["full_text"]) == 100 for r in s)


# ---- building documents from the data agent's tables ----
def filing_rows(**kw):
    base = dict(ticker="AAPL", accession="0000320193-25-000010", form="8-K",
                filing_date=pd.Timestamp("2025-01-30"), effective_date=pd.Timestamp("2025-01-31"),
                items="2.02,9.01", url="https://www.sec.gov/x/a8-k.htm", exhibit_file="ex99.htm",
                main_text="Item 2.02 Results of Operations.", exhibit_text="Apple reported revenue.",
                error="", text_chars=60)
    base.update(kw)
    return pd.DataFrame([base])


def index_rows(accepted="2025-01-30 21:05:12", accession="0000320193-25-000010"):
    return pd.DataFrame([dict(accession=accession, accepted_utc=accepted)])


def test_filing_becomes_document_with_acceptance_time():
    docs, skipped = filing_documents(filing_rows(), index_rows())
    assert skipped == 0 and len(docs) == 1
    d = docs[0]
    assert d["document_id"] == "sec_AAPL_0000320193-25-000010"
    assert d["published_at"] == "2025-01-30T21:05:12Z"          # UTC acceptance time, not the filing date
    assert d["source_type"] == "sec" and d["document_type"] == "8-K"
    assert d["company_name"] == "Apple Inc." and "(items 2.02,9.01)" in d["title"]
    assert "Item 2.02" in d["full_text"] and "Apple reported revenue." in d["full_text"]
    assert d["accession_number"] == "0000320193-25-000010"


def test_missing_acceptance_time_assumes_end_of_filing_day():
    docs, _ = filing_documents(filing_rows(), index_rows(accepted=None))
    assert docs[0]["published_at"] == "2025-01-30T23:59:00Z"    # conservative: after the close


def test_failed_and_empty_filings_are_skipped_not_fatal():
    bad = pd.concat([filing_rows(accession="a1", error="HTTPError: 503"),
                     filing_rows(accession="a2", main_text="", exhibit_text=""),
                     filing_rows(accession="a3")], ignore_index=True)
    idx = pd.concat([index_rows(accession=a) for a in ("a1", "a2", "a3")], ignore_index=True)
    docs, skipped = filing_documents(bad, idx)
    assert [d["accession_number"] for d in docs] == ["a3"] and skipped == 2


def test_news_becomes_document_and_empty_headlines_are_skipped():
    news = pd.DataFrame([
        dict(ticker="XOM", effective_date=pd.Timestamp("2025-02-03"), seen_utc="2025-02-01 10:15:00",
             source="reuters.com", headline="exxon posts record output", url="http://r/1", tone=1.2, mentions=4),
        dict(ticker="XOM", effective_date=pd.Timestamp("2025-02-03"), seen_utc="2025-02-01 11:00:00",
             source="x.com", headline="", url="http://r/2", tone=0.0, mentions=3)])
    docs, skipped = news_documents(news)
    assert skipped == 1 and len(docs) == 1
    d = docs[0]
    assert d["source_type"] == "news" and d["published_at"] == "2025-02-01T10:15:00Z"
    assert d["title"] == d["full_text"] == "exxon posts record output"
    assert d["company_name"] == "Exxon Mobil Corporation"
    # the id is stable across runs, so signals can resume safely
    assert docs[0]["document_id"] == news_documents(news)[0][0]["document_id"]
