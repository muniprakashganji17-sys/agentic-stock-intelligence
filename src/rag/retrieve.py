import pandas as pd

def utc(value):
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

class RetrievalAgent:
    def __init__(self, collection, embedder, candidate_k: int = 25):
        self.collection, self.embedder, self.candidate_k = collection, embedder, candidate_k

    def retrieve(self, ticker: str, query: str, as_of_datetime: str, lookback_days: int = 30, top_k: int = 5) -> dict:
        ticker=ticker.strip().upper(); cutoff=utc(as_of_datetime); earliest=cutoff-pd.Timedelta(days=lookback_days)
        query_vector=self.embedder.encode([query])[0]
        n=min(self.candidate_k,max(self.collection.count(),1))
        result=self.collection.query(query_embeddings=[query_vector],n_results=n,where={"ticker":ticker},include=["documents","metadatas","distances"])
        evidence=[]; seen=set()
        for cid,text,meta,distance in zip(result["ids"][0],result["documents"][0],result["metadatas"][0],result["distances"][0]):
            published=utc(meta["published_at"])
            if published>cutoff or published<earliest or meta["document_id"] in seen: continue
            seen.add(meta["document_id"])
            evidence.append({"citation_id":cid,"doc_id":meta["document_id"],"title":meta["title"],"published_at":published.isoformat(),"short_quote":text[:700],"source_url":meta["source_url"],"relevance_score":round(max(0,min(1,1-float(distance))),4),"is_synthetic":meta.get("is_synthetic",False)})
            if len(evidence)>=top_k: break
        return {"ticker":ticker,"query":query,"as_of_datetime":cutoff.isoformat(),"lookback_days":lookback_days,"evidence":evidence}
