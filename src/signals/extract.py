"""Phase 4.1b (signals): one structured signal per document.

For every row of documents.jsonl (see data_agent/documents.py) it produces:
  - sentiment  : FinBERT (the same scorer as sentiment.py), -1 (negative) .. +1 (positive)
  - event_type, surprise, risk_flags, confidence, evidence_quote:
        from a local LLM (Ollama) for the source types in LLM_SOURCES, otherwise from simple
        keyword rules. If the LLM fails (connection, bad JSON, wrong schema), rules take over,
        so the step never stops.
Results are appended to processed/signals.jsonl; re-running skips documents already done.

Look-ahead protection: each signal gets a `trading_date` (first trading day whose 4 pm close
may use the document, from the data agent's trading calendar). Signals only ever use the
document's own text.

Settings: tickers, the Ollama model (`config.OLLAMA_MODEL`) and folders come from config.py.
The Ollama address defaults to http://localhost:11434; override with env var ASI_OLLAMA_HOST.
"""
import os
import re

import pandas as pd
import requests
from tqdm import tqdm

import config
from src.common.utils import assign_trading_date, load_trading_days, read_jsonl, write_jsonl
from src.signals.schema import LLMSignal, Signal
from src.signals.sentiment import FinBert

LLM_SOURCES = ("sec",)       # source types sent to the LLM (news are one-line headlines: rules)
MAX_LLM_CHARS = 5000         # excerpt length sent to the LLM
CLOSE_HOUR_ET = 16           # forecast is made at 4 pm US Eastern
FINBERT_MAX_LEN = 512        # tokens read per text (long filings are only partly read)
FINBERT_BATCH = 16

SYSTEM_PROMPT = (
    "You are a careful financial analyst assistant. Read the document excerpt and answer ONLY "
    "with JSON that matches the given schema. Use only facts in the excerpt. If unsure, lower "
    "the confidence instead of guessing."
)

EVENT_KEYWORDS = {
    "earnings": ["earnings", "quarterly results", "revenue", "eps", "net income", "fiscal quarter"],
    "guidance": ["guidance", "outlook", "forecast", "expects"],
    "merger_acquisition": ["acquire", "acquisition", "merger", "takeover", "buyout"],
    "legal_regulatory": ["lawsuit", "sued", "antitrust", "investigation", "fine", "sec charges", "regulator", "settlement"],
    "product": ["launch", "unveil", "new product", "release", "chip", "iphone"],
    "management_change": ["ceo", "chief executive", "resign", "appoint", "steps down", "cfo"],
    "dividend_buyback": ["dividend", "buyback", "repurchase"],
    "macro": ["inflation", "interest rate", "fed ", "tariff", "recession", "oil price"],
}
RISK_KEYWORDS = {
    "litigation": ["lawsuit", "sued", "litigation", "class action"],
    "regulatory": ["antitrust", "investigation", "regulator", "fine ", "probe"],
    "supply_chain": ["supply chain", "shortage", "disruption"],
    "guidance_cut": ["cuts guidance", "lowers guidance", "lowered outlook", "warns"],
    "liquidity_debt": ["downgrade", "default", "debt", "liquidity"],
    "cybersecurity": ["cyber", "breach", "hack", "ransomware"],
    "geopolitical": ["war", "sanction", "tariff", "geopolit"],
}


# ---------- helpers ----------
def focus_text(doc: dict) -> str:
    """Skip legal boilerplate at the start of SEC filings (simple heuristics)."""
    text = doc["full_text"]
    if doc["source_type"] != "sec":
        return text
    if doc["document_type"] == "8-K":
        m = re.search(r"item\s+\d\.\d{2}", text, re.I)
        if m:
            return text[m.start():]
    else:
        hits = list(re.finditer(r"management.s discussion and analysis", text, re.I))
        if hits:   # the first hit is usually the table of contents
            return text[(hits[1] if len(hits) > 1 else hits[0]).start():]
    return text


def rule_based(text: str) -> dict:
    t = text.lower()
    scores = {k: sum(t.count(w) for w in words) for k, words in EVENT_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    event = best if scores[best] > 0 else "other"
    flags = [k for k, words in RISK_KEYWORDS.items() if any(w in t for w in words)] or ["none"]
    return {"event_type": event, "surprise": "none", "risk_flags": flags,
            "confidence": 0.3, "evidence_quote": ""}


# ---------- FinBERT (shared scorer from sentiment.py) ----------
def finbert_sentiment(scorer, texts: list) -> list:
    """net sentiment = P(positive) - P(negative); scorer.predict_proba returns pos, neg, neu."""
    probs = scorer.predict_proba(texts, FINBERT_MAX_LEN, FINBERT_BATCH)
    return [round(float(p[0] - p[1]), 4) for p in probs]


# ---------- local LLM (Ollama) ----------
def ollama_host() -> str:
    return os.environ.get("ASI_OLLAMA_HOST", "http://localhost:11434")


def call_ollama(prompt: str, model: str, host: str, timeout: int = 300) -> str:
    payload = {"model": model, "stream": False, "options": {"temperature": 0},
               "format": LLMSignal.model_json_schema(),
               "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt}]}
    r = requests.post(f"{host}/api/chat", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()["message"]["content"]


def build_prompt(doc: dict, excerpt: str) -> str:
    return (
        f"Company: {doc['company_name']} ({doc['ticker']})\n"
        f"Document type: {doc['document_type']}\nTitle: {doc['title']}\n\n"
        f"Excerpt:\n{excerpt}\n\n"
        "Return JSON with: event_type; surprise (none/low/high = how unexpected the news is); "
        "risk_flags (list, use [\"none\"] if no risk); confidence (0 to 1); "
        "evidence_quote (a short exact quote from the excerpt)."
    )


def llm_signal(doc: dict, caller=call_ollama, retries: int = 2) -> LLMSignal:
    """Ask the LLM; retry if the JSON is invalid. Raises if all attempts fail."""
    prompt = build_prompt(doc, focus_text(doc)[:MAX_LLM_CHARS])
    last_error = None
    for _ in range(retries + 1):
        try:
            return LLMSignal.model_validate_json(caller(prompt, config.OLLAMA_MODEL, ollama_host()))
        except Exception as e:       # bad JSON, schema mismatch, connection problem
            last_error = e
    raise RuntimeError(f"LLM failed after {retries + 1} attempts: {last_error}")


# ---------- main loop ----------
def run(use_llm: bool = True, limit: int = None, scorer=None):
    """Score every document in documents.jsonl that has no signal yet.

    use_llm=False -> rules only (fast; for a quick test or a slow laptop).
    limit=N       -> only N new documents (for testing).
    scorer        -> a FinBert-like object (default: the real FinBERT from sentiment.py).
    """
    docs = read_jsonl(os.path.join(config.PROCESSED_DIR, "documents.jsonl"))
    if not docs:
        raise FileNotFoundError("documents.jsonl is missing or empty. Run data_agent.documents.run() first.")
    trading_days = load_trading_days()
    if trading_days is None:
        raise RuntimeError("prices.parquet not found. Run data_agent.prices.run() first (needed for trading dates).")
    out_path = os.path.join(config.PROCESSED_DIR, "signals.jsonl")
    done = {r["document_id"] for r in read_jsonl(out_path)}
    todo = [d for d in docs if d["document_id"] not in done]
    if limit:
        todo = todo[:limit]
    print(f"{len(todo)} documents to process ({len(done)} already done)")
    if not todo:
        return

    scorer = scorer or FinBert()
    llm_sources = set(LLM_SOURCES) if use_llm else set()
    skipped = llm_failures = 0

    for i in tqdm(range(0, len(todo), FINBERT_BATCH), desc="signals"):
        batch = todo[i:i + FINBERT_BATCH]
        texts = [f"{d['title']}. {focus_text(d)}"[:2000] for d in batch]
        sentiments = finbert_sentiment(scorer, texts)
        records = []
        for d, sent in zip(batch, sentiments):
            td = assign_trading_date(d["published_at"], trading_days, CLOSE_HOUR_ET)
            if pd.isna(td):
                skipped += 1
                continue
            method, fields = "rules", None
            if d["source_type"] in llm_sources:
                try:
                    fields, method = llm_signal(d).model_dump(), "llm"
                except Exception:
                    llm_failures += 1
            if fields is None:
                fields = rule_based(f"{d['title']} {focus_text(d)[:3000]}")
            records.append(Signal(
                document_id=d["document_id"], ticker=d["ticker"], published_at=d["published_at"],
                trading_date=td.strftime("%Y-%m-%d"), source_type=d["source_type"],
                sentiment=sent, method=method, **fields).model_dump())
        write_jsonl(out_path, records, mode="a")
    print(f"Done. Skipped (no later trading day): {skipped}. LLM failures -> rules: {llm_failures}")
