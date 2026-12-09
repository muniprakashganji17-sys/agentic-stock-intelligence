# System Flow and Source Layout

This document translates the module docstrings into the project's intended
point-in-time stock-forecasting workflow. A forecast is made **at the close of
one trading day**. Information whose `effective_date` is after that date is
never eligible for that forecast.

## Source tree

```text
src/
+-- data_agent/                  # acquire and time-align raw market evidence
|   +-- prices.py                 # daily OHLCV prices -> prices.parquet
|   +-- macro.py                  # FRED macro data -> macro.parquet
|   +-- edgar.py                  # SEC filing index -> filings.parquet
|   +-- filing_text.py            # 8-K and exhibit text -> filing_text.parquet
|   +-- news.py                   # company news from GDELT -> news.parquet
|   `-- documents.py              # filings + news -> documents.jsonl (RAG input contract)
+-- rag/                         # prepare and retrieve date-valid text evidence
|   +-- chunking.py               # filings/news -> chunks.parquet
|   +-- embed.py                  # chunks -> embedding arrays
|   +-- retrieve.py               # filtered semantic search for a ticker/date
+-- signals/
|   +-- sentiment.py              # FinBERT chunk scores -> chunk_sentiment.parquet
|   +-- schema.py                 # contract of one event signal (event, surprise, risk flags)
|   +-- extract.py                # per-document sentiment + LLM/rule event signals -> signals.jsonl
|   +-- aggregate.py              # signals -> daily features -> signal_features.parquet
|   `-- evaluate.py               # accuracy of the sentiment signal against hand labels
+-- forecasting/
|   +-- features.py               # modelling table, targets, and feature groups
+-- baselines/                    # reference forecasting models and evaluation
|   +-- price_ml.py               # persistence, logistic, and XGBoost baselines
|   +-- arima.py                  # per-ticker ARIMA baseline
|   +-- lstm.py                   # 21-day LSTM baseline
+-- orchestration/                # typed forecast-run control plane
|   +-- schemas.py                # request, evidence, signals, forecast, and run contracts
|   +-- runner.py                 # compose retrieve -> signal -> forecast -> critic stages
|   +-- guards.py                 # input, evidence, signal, and forecast invariants
|   +-- registry.py               # input/model version fingerprints
|   +-- store.py                  # append-only JSONL run ledger
|-- critic/                       # critic agent and its owned contracts
|   +-- schemas.py                # verdicts, scores, checks, and reason codes
|   `-- agent.py                  # integrity checks, scoring, verdicts, adjustments
+-- common/                       # shared time rule (trading_date) and JSONL helpers
+-- backtest/                     # package reserved for run-ledger backtesting/reporting
`-- __init__.py                   # root package marker
```

`__init__.py` files mark the packages. They currently contain no runtime
logic. The `critic/` package owns the critic agent and all critic-specific
schemas. `orchestration/runner.py` composes that agent with the retrieval,
signal, and forecast stages, invokes it before the ledger write, and records
its auditable verdict in the run. The empty `backtest/` package remains an
extension point; models currently report validation metrics directly from
`baselines/`.

## Module responsibilities and outputs

| System role | Module(s) | Work performed | Main output/hand-off |
| --- | --- | --- | --- |
| Data Agent | `data_agent/prices.py` | Downloads/caches daily OHLCV data (Stooq with Yahoo fallback), cleans it, and combines configured tickers. | `data/processed/prices.parquet` |
| Data Agent | `data_agent/macro.py` | Retrieves daily and first-release monthly FRED series; makes each value usable only on its public `available_date`. | `data/processed/macro.parquet` |
| Data Agent | `data_agent/edgar.py` | Builds a 10-K/10-Q/8-K index and calculates each filing's trading-day `effective_date`. | `data/processed/filings.parquet` |
| Data Agent | `data_agent/filing_text.py` | Fetches and cleans 8-K main documents plus press-release exhibits while retaining filing metadata. | `data/processed/filing_text.parquet` |
| Data Agent | `data_agent/news.py` | Queries GDELT in BigQuery, attributes/filter news, derives headlines, and calculates effective dates. | `data/processed/news.parquet` |
| Data Agent | `data_agent/documents.py` | Builds one validated document per 8-K filing / news headline from the tables above, with UTC publication time. | `data/processed/documents.jsonl` |
| Retrieval & Summarizer | `rag/chunking.py` | Splits filing text into main/exhibit passages and turns each news headline into a chunk. | `data/processed/chunks.parquet` |
| Retrieval & Summarizer | `rag/embed.py` | Encodes chunks with BGE-small into normalised vectors, safely cached in blocks. | `chunk_embeddings.npy`, `chunk_ids.npy` |
| Retrieval & Summarizer | `rag/retrieve.py` | Filters by ticker and `effective_date` before exact vector ranking. | Ranked `Evidence` candidates for the requested date |
| Signal Extraction | `signals/sentiment.py` | Uses FinBERT to generate positive, negative, neutral, and net-sentiment scores per chunk. | `data/processed/chunk_sentiment.parquet` |
| Signal Extraction | `signals/extract.py`, `signals/schema.py` | Scores each document with FinBERT and extracts event type, surprise, risk flags and a quote with a local LLM (keyword rules as fallback); assigns each a `trading_date`. | `data/processed/signals.jsonl` |
| Signal Extraction | `signals/aggregate.py`, `signals/evaluate.py` | Aggregates signals to one row per ticker/trading day; checks sentiment against hand labels. | `data/processed/signal_features.parquet`, `data/results/signal_label_sheet.csv` |
| Forecasting | `forecasting/features.py` | Joins price, macro, and event features; creates next-day direction and next-five-day realised-volatility targets; assigns time splits. | `data/processed/dataset.parquet` |
| Forecasting | `baselines/price_ml.py`, `baselines/arima.py`, `baselines/lstm.py` | Establishes price-only, price/macro/event, ARIMA, and sequence-model forecast benchmarks. | Direction and volatility metrics in `data/results/` |
| Critic | `critic/agent.py`, `critic/schemas.py` | Runs integrity checks, scores evidence/conflict/confidence, and approves, adjusts, or rejects the completed forecast before it is published. | `CriticReview` and final run status |
| Explanation & Dashboard | `orchestration/schemas.py`, `orchestration/store.py`, `orchestration/registry.py` | Serialises the request, evidence, signals, forecast, critic notes, error state, and version fingerprints; appends them to a ledger for a dashboard/backtest consumer. | JSONL forecast-run ledger |

## Expected end-to-end workflow

```mermaid
flowchart LR
    A[Prices / FRED / SEC / GDELT] --> B[Data Agent tables]
    B --> C[Chunks]
    C --> D[Embeddings + FinBERT scores]
    B --> E[Feature table]
    D --> F[Date-valid retrieval]
    F --> G[SignalSet]
    E --> H[Forecast model]
    G --> H
    H --> I[Critic review]
    I --> J[JSONL ledger]
    J --> K[Dashboard and backtest]
```

1. **Ingest and prepare data.** Run prices first, then macro (which uses the
   price trading calendar). Build the SEC filing index before fetching filing
   text. News ingestion is independent of filings. All raw downloads are
   cached under `data/raw/`; cleaned tables are written to `data/processed/`.

2. **Build the text corpus.** Feed `filing_text.parquet` and `news.parquet`
   into chunking, then embed the resulting chunks. Run FinBERT over the same
   chunk table. Chunk IDs keep embeddings and sentiment rows aligned with the
   original text and source metadata.
   Separately, `data_agent/documents.py` exports the same filings and headlines as
   `documents.jsonl` (see [data contract](docs/DATA_CONTRACT.md)) for the RAG pipeline, and
   `signals/extract.py` turns each document into a structured event signal.

3. **Build the modelling table.** `forecasting/features.py` combines prices,
   macro data, and date-available event scores. It produces one row per
   ticker/date, where all features are known at that day's close. It writes
   forward-looking labels only for evaluation, never as features.

4. **Train and evaluate forecasting candidates.** Start with the baselines on
   the training split and compare them on validation. The feature groups allow
   an ablation from price-only to price + macro + events. ARIMA and LSTM use
   the same validation discipline. The test period remains locked until the
   final one-time evaluation.

5. **Run a point-in-time forecast.** Create a `ForecastRequest` with ticker,
   `as_of_date`, horizon, and data/model versions. `ForecastOrchestrator`
   obtains market context, retrieves only date-valid evidence, extracts a
   `SignalSet`, calls the forecast stage, then runs the critic before recording
   the outcome.

6. **Review and publish.** The critic performs integrity checks and evaluates
   evidence quality, signal conflict, and confidence. It can approve a forecast,
   make bounded adjustments, or reject it. The ledger always contains the
   verdict, scores, checks, reason codes, notes, and original/adjusted values.

## Contracts and safeguards

- `ForecastRequest`: uppercase ticker, forecast date, `1d` or `5d` horizon,
  plus data and model version identifiers.
- `Evidence`: chunk ID, effective date, text, source fields, and optional
  retrieval similarity. Evidence after the forecast date is rejected.
- `SignalSet`: sentiment, event types, surprise level, risk flags,
  confidence, and only IDs drawn from retrieved evidence.
- `Forecast`: direction (`up`, `down`, or `flat`), probability up, volatility,
  uncertainty, and optional feature contributions.
- `CriticReview` (in `critic/schemas.py`): overall and per-target approve/adjust/reject verdicts,
  reason codes, notes, scores, integrity checks, and original/adjusted values.

The principal anti-leakage rule is repeated at each layer: prices and macro
features are available by their publication date; filings and news receive an
effective trading date; retrieval filters by that date before ranking; feature
splits are chronological; and scaling/model fitting uses training rows only.
