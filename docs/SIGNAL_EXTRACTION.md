# Document export and event-signal extraction

Turns the data agent's filings and news into one document table (`documents.jsonl`, the RAG input
contract) and then into numbers the forecasting model can use: sentiment, event type, surprise,
risk flags and a supporting quote per document, plus a daily feature table.
File formats: see [DATA_CONTRACT.md](DATA_CONTRACT.md).

```
filings + filing_text + news  ->  documents.jsonl  ->  signals.jsonl  ->  signal_features.parquet
      (data agent)               data_agent/documents   signals/extract    signals/aggregate
```

## Run it (from the project root)
First run the data agent: `prices` (always), then `edgar` -> `filing_text` and/or `news`.

| # | Command | Output (in `data/processed/`) |
|---|---|---|
| 1 | `python run_signals.py documents` | `documents.jsonl`, `documents_sample.jsonl` |
| 2 | `python run_signals.py signals --no-llm --limit 50` | quick test: rules + FinBERT, 50 documents |
| 3 | `python run_signals.py signals` | `signals.jsonl` (all documents; safe to stop and re-run, it resumes) |
| 4 | `python run_signals.py features` | `signal_features.parquet` |

In a notebook: `from src.data_agent import documents; documents.run()` and
`from src.signals import extract; extract.run(use_llm=False, limit=50)`.

- The first FinBERT run downloads the model (about 400 MB).
- With the LLM: install [Ollama](https://ollama.com), run `ollama pull <model>` for the model named in
  `config.OLLAMA_MODEL`, keep Ollama running. The address defaults to `http://localhost:11434`;
  set env var `ASI_OLLAMA_HOST` to change it. If your machine is slow, use `--no-llm`
  (SEC filings then use keyword rules).

## Quality check for the report
1. `python run_signals.py label-sheet` creates `data/results/signal_label_sheet.csv`.
2. Open it in Excel and fill `human_sentiment` (-1, 0 or 1) for ~100 rows.
3. `python run_signals.py evaluate` prints accuracy and per-class scores.

## Design choices
1. **Look-ahead protection.** Every document gets a `trading_date` using the 4 PM New York cut-off and
   the real price calendar. Signals use only the document's own text.
2. **Two-layer signal agent.** FinBERT (the same scorer as `signals/sentiment.py`) scores every document.
   A local LLM extracts event type, surprise, risk flags and a quote from SEC filings. If the LLM is
   off or fails, keyword rules take over, so the run never stops (`method` records which was used).
3. **Structured, validated output.** The LLM must return JSON matching a schema (`signals/schema.py`);
   invalid answers are retried twice, then replaced by rules.
4. **Resumable.** Each step saves its results and skips finished work.
5. **Free.** Only open-source / local models.

## Known limits
- `call_ollama` talks to a local, unauthenticated Ollama server. Ollama Cloud (used by the RAG
  summarizer) needs an `Authorization` header and is not wired in here.
- Small local LLMs can be inconsistent, and the hand-label set is small.
- `signal_features.parquet` is not yet joined into `forecasting/features.py`; it is an extra feature
  group for the ablation study.
