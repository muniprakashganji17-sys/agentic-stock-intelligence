```python name=src/rag/chunking.py
"""RAG document chunking and legacy SEC/news chunk compatibility."""

import hashlib
import os
import re

import pandas as pd

import config


MAX_CHARS = 1200
MIN_CHARS = 60


# SEC page-header lines at the very top of an exhibit
_BOILER = re.compile(
    r"^(?:ex(?:hibit)?[-_ ]?\d+(?:\.\d+)?|\d{1,2}|document|"
    r"[\w\-.]+\.html?|exhibit\s+\d+(?:\.\d+)?)$",
    re.I,
)
_ITEM = re.compile(r"^\s*item\s+\d\.\d{2}\b", re.I)
_SIGN = re.compile(r"^\s*signatures?\s*$", re.I)


def strip_exhibit_header(text, max_lines=10):
    """Remove SEC page-header lines from the beginning of an exhibit."""
    lines = str(text).split("\n")

    head = [
        line
        for line in lines[:max_lines]
        if line.strip() and not _BOILER.match(line.strip())
    ]

    return "\n".join(head + lines[max_lines:]).strip()


def strip_main(text):
    """Return the 8-K body without the cover page and signature block."""
    lines = str(text).split("\n")
    start = next(
        (index for index, line in enumerate(lines) if _ITEM.match(line)),
        0,
    )

    signatures = [
        index
        for index, line in enumerate(lines)
        if _SIGN.match(line) and index > start
    ]

    end = signatures[-1] if signatures else len(lines)
    return "\n".join(lines[start:end]).strip()


def _split_long(paragraph, max_chars):
    """Split an over-long paragraph at sentence boundaries or whitespace."""
    pieces = []
    current = ""

    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars

            if current:
                pieces.append(current)
                current = ""

            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()

        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()

    if current:
        pieces.append(current)

    return pieces


def _chunk_text_legacy(text, max_chars=MAX_CHARS, min_chars=MIN_CHARS):
    """Original character-based SEC chunking implementation."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if min_chars < 0:
        raise ValueError("min_chars must be >= 0")

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n+", str(text))
        if paragraph.strip()
    ]

    units = []

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            units.extend(_split_long(paragraph, max_chars))
        else:
            units.append(paragraph)

    chunks = []
    current = ""

    for unit in units:
        if current and len(current) + 1 + len(unit) > max_chars:
            chunks.append(current)
            current = unit
        else:
            current = f"{current}\n{unit}" if current else unit

    if current:
        chunks.append(current)

    merged = []

    for chunk in chunks:
        if merged and len(chunk) < min_chars:
            merged[-1] = f"{merged[-1]}\n{chunk}"
        else:
            merged.append(chunk)

    if len(merged) > 1 and len(merged[0]) < min_chars:
        merged[1] = f"{merged[0]}\n{merged[1]}"
        merged = merged[1:]

    return merged


def chunk_text(
    text,
    chunk_size=350,
    overlap=50,
    *,
    max_chars=None,
    min_chars=None,
):
    """
    Split text into overlapping word-based chunks.

    The max_chars/min_chars keyword arguments preserve compatibility with the
    original character-based SEC chunking API.
    """
    if max_chars is not None or min_chars is not None:
        return _chunk_text_legacy(
            text,
            max_chars if max_chars is not None else MAX_CHARS,
            min_chars if min_chars is not None else MIN_CHARS,
        )

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = str(text).split()
    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap

    return chunks


def chunk_documents(
    df: pd.DataFrame,
    chunk_size: int = 350,
    overlap: int = 50,
) -> pd.DataFrame:
    """Convert generic RAG documents into citation-ready chunks."""
    records = []

    for _, row in df.iterrows():
        full_text = str(row.get("full_text", "") or "").strip()

        if not full_text:
            continue

        published_at = pd.Timestamp(row["published_at"])

        if published_at.tzinfo is None:
            published_at = published_at.tz_localize("UTC")
        else:
            published_at = published_at.tz_convert("UTC")

        document_id = str(row["document_id"])

        for number, text in enumerate(
            chunk_text(full_text, chunk_size, overlap)
        ):
            records.append({
                "citation_id": f"{document_id}_CHUNK_{number:04d}",
                "document_id": document_id,
                "ticker": str(row["ticker"]).strip().upper(),
                "company_name": str(row["company_name"]),
                "source_type": str(row["source_type"]),
                "document_type": str(row["document_type"]),
                "title": str(row["title"]),
                "published_at": published_at.isoformat(),
                "source_url": str(row["source_url"]),
                "chunk_number": number,
                "chunk_text": text,
                "is_synthetic": bool(row.get("is_synthetic", False)),
                "accession_number": str(
                    row.get("accession_number", "") or ""
                ),
            })

    return pd.DataFrame(records)


def _cid(*parts):
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:16]


def filing_chunks(filings):
    """Convert 8-K filing rows into SEC exhibit/main chunks."""
    rows = []

    for row in filings.itertuples(index=False):
        if isinstance(getattr(row, "error", None), str) and row.error:
            continue

        filing_sources = (
            ("exhibit", row.exhibit_text, strip_exhibit_header),
            ("main", row.main_text, strip_main),
        )

        for doc_type, raw_text, cleaner in filing_sources:
            if not isinstance(raw_text, str) or not raw_text.strip():
                continue

            text = cleaner(raw_text)

            for number, chunk in enumerate(
                chunk_text(
                    text,
                    max_chars=MAX_CHARS,
                    min_chars=MIN_CHARS,
                )
            ):
                rows.append({
                    "chunk_id": _cid(row.accession, doc_type, number),
                    "ticker": row.ticker,
                    "effective_date": pd.Timestamp(row.effective_date),
                    "doc_type": doc_type,
                    "source_id": row.accession,
                    "items": row.items,
                    "url": row.url,
                    "chunk_index": number,
                    "text": chunk,
                })

    return pd.DataFrame(rows)


def news_chunks(news):
    """Convert news rows into one chunk per non-empty headline."""
    valid_news = news[
        news["headline"].fillna("").str.strip() != ""
    ].copy()

    output = pd.DataFrame({
        "chunk_id": [
            _cid("news", url)
            for url in valid_news["url"]
        ],
        "ticker": valid_news["ticker"].to_numpy(),
        "effective_date": pd.to_datetime(
            valid_news["effective_date"]
        ).to_numpy(),
        "doc_type": "news",
        "source_id": valid_news["source"].to_numpy(),
        "items": None,
        "url": valid_news["url"].to_numpy(),
        "chunk_index": 0,
        "text": valid_news["headline"].str.strip().to_numpy(),
    })

    return output.drop_duplicates("chunk_id").reset_index(drop=True)


def build(filings, news):
    """Combine filing and news chunks into one chunk table."""
    combined = pd.concat(
        [filing_chunks(filings), news_chunks(news)],
        ignore_index=True,
    )

    combined["n_chars"] = combined["text"].str.len()

    return combined.sort_values(
        ["ticker", "effective_date", "doc_type", "chunk_index"]
    ).reset_index(drop=True)


def run():
    """Generate the legacy processed chunks parquet file."""
    filings = pd.read_parquet(
        os.path.join(config.PROCESSED_DIR, "filing_text.parquet")
    )
    news = pd.read_parquet(
        os.path.join(config.PROCESSED_DIR, "news.parquet")
    )

    print(
        "Exhibit header check "
        "(first 5 lines BEFORE -> AFTER cleaning) for 3 filings:"
    )

    exhibit_rows = filings[
        filings["exhibit_text"].fillna("") != ""
    ]

    for row in exhibit_rows.sample(
        3,
        random_state=1,
    ).itertuples():
        before = row.exhibit_text.split("\n")[:5]
        after = strip_exhibit_header(row.exhibit_text).split("\n")[:3]

        print(
            f"  {row.ticker} {row.accession}\n"
            f"    BEFORE: {before}\n"
            f"    AFTER : {after}"
        )

    chunks = build(filings, news)
    output = os.path.join(config.PROCESSED_DIR, "chunks.parquet")
    chunks.to_parquet(output, index=False)

    print("\nChunks by type and ticker:")
    print(
        chunks.groupby(["doc_type", "ticker"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    print("\nChunk length (characters) by type:")
    print(
        chunks.groupby("doc_type")["n_chars"]
        .describe()[["count", "min", "50%", "max"]]
        .round(0)
        .to_string()
    )

    print(
        f"\nUnique chunk ids: {chunks['chunk_id'].is_unique} "
        f"| Saved {len(chunks)} chunks to {output}"
    )

    for doc_type in ("exhibit", "main", "news"):
        selected = chunks[chunks["doc_type"] == doc_type]

        if len(selected):
            row = selected.sample(1, random_state=3).iloc[0]

            print(
                f"\nSample {doc_type} chunk "
                f"({row['ticker']}, effective "
                f"{str(row['effective_date'])[:10]}):\n"
                f"{row['text'][:400]}"
            )

    return chunks
```
