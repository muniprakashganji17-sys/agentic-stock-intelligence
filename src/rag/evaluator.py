import pandas as pd
from .retrieve import utc

def evaluate_cases(retriever, cases: list[dict]) -> tuple[pd.DataFrame, dict]:
    rows=[]
    for case in cases:
        r=retriever.retrieve(case["ticker"],case["query"],case["as_of_datetime"],case.get("lookback_days",30),case.get("top_k",5))
        returned=[e["doc_id"] for e in r["evidence"]]; expected=set(case.get("expected_document_ids",[]))
        relevant=sum(x in expected for x in returned) if expected else None
        rows.append({"ticker":case["ticker"],"retrieved_count":len(returned),"precision_at_k":relevant/len(returned) if expected and returned else None,"recall_at_k":relevant/len(expected) if expected else None,"reciprocal_rank":next((1/(i+1) for i,x in enumerate(returned) if x in expected),0.0) if expected else None,"future_leakage_count":sum(utc(e["published_at"])>utc(r["as_of_datetime"]) for e in r["evidence"]),"citation_complete":all(e.get("citation_id") and e.get("source_url") for e in r["evidence"])})
    df=pd.DataFrame(rows)
    summary={"cases":len(df),"future_leakage_count":int(df["future_leakage_count"].sum()),"citation_completeness_rate":float(df["citation_complete"].mean()),"mean_precision_at_k":float(df["precision_at_k"].dropna().mean()) if df["precision_at_k"].notna().any() else None,"mean_recall_at_k":float(df["recall_at_k"].dropna().mean()) if df["recall_at_k"].notna().any() else None,"mrr":float(df["reciprocal_rank"].dropna().mean()) if df["reciprocal_rank"].notna().any() else None}
    return df,summary
