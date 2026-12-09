"""Phase 4.1d (signals): check the extractor against your own hand labels (a number for the report).

1) label_sheet()  -> data/results/signal_label_sheet.csv   (or: python run_signals.py label-sheet)
2) Open it in Excel; in the human_sentiment column type -1 (negative), 0 (neutral) or 1 (positive)
   for ~100 rows (judge from the title / excerpt, not from the model's number).
3) evaluate()     -> accuracy, precision/recall/F1      (or: python run_signals.py evaluate)
"""
import os

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

import config
from src.common.utils import read_jsonl

SHEET = os.path.join(config.DATA_ROOT, "results", "signal_label_sheet.csv")


def to_class(x: float, thr: float = 0.15) -> int:
    return 1 if x > thr else (-1 if x < -thr else 0)


def make_label_sheet(n: int = 100, seed: int = 42):
    docs = pd.DataFrame(read_jsonl(os.path.join(config.PROCESSED_DIR, "documents.jsonl")))
    sigs = pd.DataFrame(read_jsonl(os.path.join(config.PROCESSED_DIR, "signals.jsonl")))
    if docs.empty or sigs.empty:
        raise RuntimeError("Run the documents and signals steps first.")
    df = docs.merge(sigs[["document_id", "sentiment"]], on="document_id")
    df = df.sample(n=min(n, len(df)), random_state=seed)
    out = pd.DataFrame({"document_id": df["document_id"], "ticker": df["ticker"],
                        "title": df["title"], "excerpt": df["full_text"].str[:500],
                        "model_sentiment": df["sentiment"], "human_sentiment": ""})
    os.makedirs(os.path.dirname(SHEET), exist_ok=True)
    out.to_csv(SHEET, index=False)
    print(f"Label sheet written to {SHEET}. Fill the human_sentiment column (-1, 0, 1).")


def evaluate():
    df = pd.read_csv(SHEET)
    df = df[df["human_sentiment"].notna() & (df["human_sentiment"].astype(str).str.strip() != "")]
    if df.empty:
        raise RuntimeError("No labels found. Fill the human_sentiment column first.")
    y_true = df["human_sentiment"].astype(float).astype(int)
    y_pred = df["model_sentiment"].apply(to_class)
    print(f"Labeled rows: {len(df)}")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.3f}")
    print(classification_report(y_true, y_pred, labels=[-1, 0, 1],
                                target_names=["negative", "neutral", "positive"], zero_division=0))
