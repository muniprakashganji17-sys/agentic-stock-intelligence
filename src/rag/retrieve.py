"""Legacy exact-vector retrieval and the PR's ChromaDB RetrievalAgent."""

import os

import numpy as np
import pandas as pd

import config


QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)  # recommended by the BGE model

SHOW = [
    "rank",
    "similarity",
    "ticker",
    "effective_date",
    "doc_type",
    "text",
    "url",
    "chunk_id",
    "source_id",
]


# Existing retrieval API

class Retriever:
    def __init__(self, chunks, emb, encoder):
        if len(chunks) != len(emb):
            raise ValueError(f"{len(chunks)} chunks but {len(emb)} vectors")

        self.chunks = chunks.reset_index(drop=True)
        self.emb = emb
        self.encoder = encoder
        self._ticker = self.chunks["ticker"].to_numpy()
        self._date = pd.to_datetime(
            self.chunks["effective_date"]
        ).to_numpy()
        self._type = self.chunks["doc_type"].to_numpy()

    @classmethod
    def load(cls, encoder=None):
        from src.rag import embed

        chunks = pd.read_parquet(
            os.path.join(config.PROCESSED_DIR, "chunks.parquet")
        )
        embeddings = np.load(
            os.path.join(config.PROCESSED_DIR, "chunk_embeddings.npy")
        )
        ids = np.load(
            os.path.join(config.PROCESSED_DIR, "chunk_ids.npy")
        )

        if not np.array_equal(
            ids,
            chunks["chunk_id"].to_numpy().astype(str),
        ):
            raise ValueError(
                "chunk_embeddings.npy does not match chunks.parquet "
                "- rerun embed.run()"
            )

        return cls(
            chunks,
            embeddings,
            encoder or embed.load_encoder(),
        )

    def embed_query(self, query):
        vector = self.encoder.encode(
            [QUERY_PREFIX + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
        return vector.astype(np.float32)

    def candidates(self, ticker, as_of, lookback_days=None, doc_types=None):
        """Row numbers allowed at prediction time `as_of`."""
        as_of = np.datetime64(pd.Timestamp(as_of).normalize())
        allowed = (self._ticker == ticker) & (self._date <= as_of)

        if lookback_days is not None:
            allowed &= self._date >= (
                as_of - np.timedelta64(int(lookback_days), "D")
            )

        if doc_types is not None:
            allowed &= np.isin(self._type, list(doc_types))

        return np.flatnonzero(allowed)

    def search(
        self,
        query,
        ticker,
        as_of,
        k=5,
        lookback_days=None,
        doc_types=None,
        qvec=None,
    ):
        rows = self.candidates(
            ticker,
            as_of,
            lookback_days,
            doc_types,
        )

        if len(rows) == 0:
            return pd.DataFrame(columns=SHOW)

        query_vector = (
            self.embed_query(query) if qvec is None else qvec
        )
        similarities = self.emb[rows] @ query_vector
        top = np.argsort(-similarities, kind="stable")[:k]

        output = self.chunks.iloc[rows[top]].copy()
        output["similarity"] = similarities[top].round(3)
        output["rank"] = np.arange(1, len(top) + 1)

        return output[SHOW].reset_index(drop=True)


def audit(
    retriever,
    query="quarterly results revenue earnings per share outlook",
    k=5,
    lookback_days=30,
):
    """Audit the legacy retrieval flow for look-ahead leakage."""
    query_vector = retriever.embed_query(query)
    chunks = retriever.chunks

    filings = chunks[
        (chunks["doc_type"] == "exhibit")
        & chunks["items"].fillna("").str.contains("2.02")
    ]
    filings = (
        filings.groupby("source_id")
        .agg(
            ticker=("ticker", "first"),
            eff=("effective_date", "first"),
        )
        .reset_index()
    )

    hit = 0
    leak = 0

    for filing in filings.itertuples():
        effective_date = pd.Timestamp(filing.eff)
        on_day = retriever.search(
            query,
            filing.ticker,
            effective_date,
            k=k,
            lookback_days=lookback_days,
            qvec=query_vector,
        )
        day_before = retriever.search(
            query,
            filing.ticker,
            effective_date - pd.offsets.BDay(1),
            k=k,
            lookback_days=lookback_days,
            qvec=query_vector,
        )

        hit += int((on_day["source_id"] == filing.source_id).any())
        leak += int(
            (day_before["source_id"] == filing.source_id).any()
        )

        assert (
            pd.to_datetime(on_day["effective_date"]) <= effective_date
        ).all()

    count = len(filings)
    print(
        f"Audit over {count} earnings 8-Ks "
        f"(top {k}, last {lookback_days} days):"
    )
    print(
        f"  found on its effective day : {hit}/{count} = "
        f"{hit / count:.0%}"
    )
    print(f"  found the day BEFORE (leak): {leak}/{count} <- must be 0")

    return hit, leak, count


def run():
    retriever = Retriever.load()

    print(
        "\nExample: NVDA, earnings season "
        "(NVIDIA reported after the close on 22 May 2024)"
    )

    for day in ("2024-05-22", "2024-05-23"):
        print(f"\n--- as_of {day} ---")
        results = retriever.search(
            "earnings results revenue and guidance",
            "NVDA",
            day,
            k=3,
            lookback_days=30,
        )

        for row in results.itertuples():
            print(
                f"  [{row.rank}] sim {row.similarity} | "
                f"{str(row.effective_date)[:10]} | {row.doc_type} | "
                f"{row.text[:110]!r}"
            )

    print()
    audit(retriever)
    return retriever


# PR ChromaDB retrieval API

def utc(value):
    timestamp = pd.Timestamp(value)
    return (
        timestamp.tz_localize("UTC")
        if timestamp.tzinfo is None
        else timestamp.tz_convert("UTC")
    )


class RetrievalAgent:
    def __init__(self, collection, embedder, candidate_k: int = 25):
        self.collection = collection
        self.embedder = embedder
        self.candidate_k = candidate_k

    def retrieve(
        self,
        ticker: str,
        query: str,
        as_of_datetime: str,
        lookback_days: int = 30,
        top_k: int = 5,
    ) -> dict:
        ticker = ticker.strip().upper()
        cutoff = utc(as_of_datetime)
        earliest = cutoff - pd.Timedelta(days=lookback_days)
        query_vector = self.embedder.encode([query])[0]
        n = min(
            self.candidate_k,
            max(self.collection.count(), 1),
        )

        result = self.collection.query(
            query_embeddings=[query_vector],
            n_results=n,
            where={"ticker": ticker},
            include=["documents", "metadatas", "distances"],
        )

        evidence = []
        seen = set()

        for citation_id, text, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            published = utc(metadata["published_at"])

            if (
                published > cutoff
                or published < earliest
                or metadata["document_id"] in seen
            ):
                continue

            seen.add(metadata["document_id"])
            evidence.append({
                "citation_id": citation_id,
                "doc_id": metadata["document_id"],
                "title": metadata["title"],
                "published_at": published.isoformat(),
                "short_quote": text[:700],
                "source_url": metadata["source_url"],
                "relevance_score": round(
                    max(0, min(1, 1 - float(distance))),
                    4,
                ),
                "is_synthetic": metadata.get("is_synthetic", False),
            })

            if len(evidence) >= top_k:
                break

        return {
            "ticker": ticker,
            "query": query,
            "as_of_datetime": cutoff.isoformat(),
            "lookback_days": lookback_days,
            "evidence": evidence,
        }
