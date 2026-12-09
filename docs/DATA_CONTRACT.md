# Data contract (shared with the whole team)

All times are stored in **UTC** like `2025-03-14T21:00:00Z`. Tickers are capitals (`AAPL`).
The study period, tickers and the train/validation/test split are defined once, in `config.py`
(`TICKERS`, `START_DATE`, `END_DATE`, `TRAIN_END`, `VAL_END`). Never split randomly.

## trading_date rule (prevents look-ahead leakage)
The forecast is made at the US market close (4:00 PM Eastern).
`trading_date` = the first trading day whose close-time forecast may use the document.
- Published before 4 PM Eastern on a trading day -> that same day.
- Published at/after 4 PM, on a weekend or holiday -> the next trading day.
Rows for a `trading_date` may only be used to predict the NEXT day's move.
This is the same rule the data agent uses for `effective_date`; the signal agent applies it with the
price calendar (`src/common/utils.py: assign_trading_date`), so market holidays roll forward too.

## Files (in `data/processed/`, not committed to Git)

Written by the data agent (`src/data_agent/`, see SYSTEM_FLOW.md): `prices.parquet`, `macro.parquet`,
`filings.parquet`, `filing_text.parquet`, `news.parquet`. Join keys across tables are `Ticker` and `Date`.

Written by the document export and signal agent (this contract):

| File | One row per | Columns |
|---|---|---|
| `documents.jsonl` | document | document_id, ticker, company_name, source_type (`sec`/`news`), document_type (`8-K`,`news_article`), title, published_at, source_url, full_text, accession_number (SEC only) |
| `signals.jsonl` | document | document_id, ticker, published_at, trading_date, source_type, sentiment (-1..1), event_type, surprise, risk_flags (list), confidence (0..1), evidence_quote, method (`llm`/`rules`) |
| `signal_features.parquet` | Ticker x trading day | Ticker, Date, n_docs, n_sec, n_news, sentiment_mean/min/max, n_risk_docs, has_earnings, has_legal, confidence_mean, sentiment_mean_5d, n_docs_5d |

`documents.jsonl` is the input the RAG pipeline expects (`src/rag`, required fields in
`src/rag/validator.py`). `signal_features.parquet` has no gaps: days without documents have 0
(neutral). Join it to the modelling table or prices on (`Ticker`, `Date`) = (`Ticker`, trading date).
A small `documents_sample.jsonl` is written next to `documents.jsonl` for sharing a quick look.

## Allowed values
- event_type: earnings, guidance, merger_acquisition, legal_regulatory, product, management_change, dividend_buyback, macro, other
- surprise: none, low, high
- risk_flags: litigation, regulatory, supply_chain, guidance_cut, liquidity_debt, cybersecurity, geopolitical, none

## Known limits (state them in the report)
- Documents are 8-K filings (main text + press-release exhibit) and news **headlines**. GDELT gives no
  article text, and the headline is rebuilt from the URL, so news signals are short-text signals.
  10-K / 10-Q text is not produced by the data agent yet.
- A news article's `published_at` is when GDELT first saw it (never earlier than publication).
  A filing without an SEC acceptance time is assumed filed at the end of its filing day.
- Sentiment (FinBERT) reads the first ~512 tokens of a text; the LLM reads the first 5000 characters
  of the filing after the cover page, so long filings are only partly read.
