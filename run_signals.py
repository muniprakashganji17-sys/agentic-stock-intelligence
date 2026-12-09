"""Run the document export and signal extraction, one step at a time.

    python run_signals.py <step> [options]

Steps (in order):
  documents   build processed/documents.jsonl from the data agent's filings and news tables
  signals     sentiment + event/risk signals per document -> processed/signals.jsonl
  features    daily signal features per ticker -> processed/signal_features.parquet
Extras:
  label-sheet  write data/results/signal_label_sheet.csv for ~100 hand labels
  evaluate     accuracy of the sentiment signal against those labels

Needs the data agent first: prices (always), plus filings + filing_text and/or news.
Notebook usage:
    from src.data_agent import documents; documents.run()
    from src.signals import extract; extract.run(use_llm=False, limit=50)
"""
import argparse


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("step", choices=["documents", "signals", "features", "label-sheet", "evaluate"])
    p.add_argument("--limit", type=int, help="signals: only this many new documents (quick test)")
    p.add_argument("--no-llm", action="store_true", help="signals: skip the local LLM (rules only)")
    a = p.parse_args(argv)

    if a.step == "documents":
        from src.data_agent import documents
        documents.run()
    elif a.step == "signals":
        from src.signals import extract
        extract.run(use_llm=not a.no_llm, limit=a.limit)
    elif a.step == "features":
        from src.signals import aggregate
        aggregate.run()
    elif a.step == "label-sheet":
        from src.signals import evaluate
        evaluate.make_label_sheet()
    elif a.step == "evaluate":
        from src.signals import evaluate
        evaluate.evaluate()


if __name__ == "__main__":
    main()
