# Agentic Stock Intelligence System
Multi-agent, retrieval-augmented system for event-driven stock forecasting.
Academic prototype. Not investment advice.

See [System Flow and Source Layout](SYSTEM_FLOW.md) for the source-tree map,
component responsibilities, and point-in-time workflow.

Every forecast is reviewed by the orchestration critic before ledger write;
the stored run includes its verdict, notes, checks, scores, and any bounded
adjustments. The critic agent and all critic-specific contracts live in
`src/critic`; orchestration imports it as a pipeline stage.

Document export and event-signal extraction (documents.jsonl for the RAG pipeline, LLM/rule
signals per document, daily signal features): see [Signal extraction](docs/SIGNAL_EXTRACTION.md)
and the shared [data contract](docs/DATA_CONTRACT.md).
