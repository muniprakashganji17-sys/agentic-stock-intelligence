import pandas as pd

def chunk_text(text: str, chunk_size: int = 350, overlap: int = 50) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    words = str(text).split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks

def chunk_documents(df: pd.DataFrame, chunk_size: int = 350, overlap: int = 50) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        for number, text in enumerate(chunk_text(row["full_text"], chunk_size, overlap)):
            records.append({
                "citation_id": f"{row['document_id']}_CHUNK_{number:04d}", "document_id": str(row["document_id"]),
                "ticker": str(row["ticker"]), "company_name": str(row["company_name"]), "source_type": str(row["source_type"]),
                "document_type": str(row["document_type"]), "title": str(row["title"]), "published_at": row["published_at"].isoformat(),
                "source_url": str(row["source_url"]), "chunk_number": number, "chunk_text": text,
                "is_synthetic": bool(row.get("is_synthetic", False)), "accession_number": str(row.get("accession_number", "") or "")
            })
    return pd.DataFrame(records)
