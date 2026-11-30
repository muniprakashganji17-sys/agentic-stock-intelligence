# RAG Retrieval and Summarizer Agent

## Scope
Loads SEC/news records, validates metadata, chunks text, creates sentence-transformer embeddings, persists them in ChromaDB on Google Drive, retrieves ticker/date-safe evidence, summarizes with Ollama Cloud, and returns citations.

## Input fields
`document_id, ticker, company_name, source_type, document_type, title, published_at, source_url, full_text`. Optional: `accession_number, language, is_synthetic`.

## Main integration
`RAGPipeline.retrieve_and_summarize(ticker, query, as_of_datetime, lookback_days, top_k)`.

## Safety and correctness
- UTC timestamps
- no evidence after `as_of_datetime`
- stable chunk citation IDs
- no-answer fallback
- cloud failure fallback
- academic prototype disclaimer

## Real-data requirement
Synthetic sample data only verifies software operation. Final evaluation requires cleaned SEC/GDELT records and manually labelled expected document IDs.

## Ollama execution mode
The Colab implementation uses Ollama's direct cloud endpoint `https://ollama.com/api/chat` with `OLLAMA_API_KEY` stored in Colab Secrets. The model name is configurable. The default is `gemma4:31b`, matching Ollama's cloud API example; select another available Ollama cloud model if required by the project guide.
