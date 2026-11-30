# Ready-to-upload RAG component

1. Copy all files into the same paths in branch `feature/rag-retrieval-summarizer`.
2. Upload real JSONL/JSON/CSV data to Google Drive: `MyDrive/Agentic_Stock_Intelligence/data/raw/`.
3. Add `OLLAMA_API_KEY` to Colab Secrets.
4. Run `notebooks/rag_retrieval_summarizer_complete.ipynb`.
5. Do not commit API keys, raw data, processed data, or ChromaDB files.

The included tests validate chunk overlap, schema normalization, citation IDs, and exclusion of future-dated evidence.
