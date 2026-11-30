import hashlib
import pandas as pd

REQUIRED_FIELDS = ["document_id", "ticker", "company_name", "source_type", "document_type", "title", "published_at", "source_url", "full_text"]

def validate_documents(df: pd.DataFrame, allowed_stocks: tuple[str, ...]) -> tuple[pd.DataFrame, dict]:
    missing = [c for c in REQUIRED_FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    work = df.copy()
    received = len(work)
    work["ticker"] = work["ticker"].fillna("").astype(str).str.strip().str.upper()
    work["full_text"] = work["full_text"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    work["published_at"] = pd.to_datetime(work["published_at"], utc=True, errors="coerce")
    work = work[work["ticker"].isin(allowed_stocks) & work["published_at"].notna() & work["full_text"].ne("")].copy()
    work["content_hash"] = work["full_text"].str.lower().map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    duplicate_flags = int(work.duplicated("document_id").sum() + work.duplicated("content_hash").sum())
    work = work.drop_duplicates("document_id").drop_duplicates("content_hash")
    synthetic = bool(work.get("is_synthetic", pd.Series(False, index=work.index)).fillna(False).any())
    report = {"received": received, "accepted": len(work), "removed": received-len(work), "duplicate_flags": duplicate_flags, "stocks": sorted(work["ticker"].unique().tolist()), "synthetic": synthetic}
    return work, report
