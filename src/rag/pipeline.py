import json
from pathlib import Path
from .config import RAGConfig
from .data_loader import load_documents
from .validator import validate_documents
from .chunking import chunk_documents
from .embed import SentenceTransformerEmbedder
from .vector_store import ChromaVectorStore
from .retrieve import RetrievalAgent
from .summarizer import EvidenceSummarizer

class RAGPipeline:
    def __init__(self, config: RAGConfig, ollama_api_key: str | None = None):
        config.validate(); self.config=config
        self.embedder=SentenceTransformerEmbedder(config.embedding_model)
        self.store=ChromaVectorStore(config.project_root/"chroma_db",config.collection_name)
        self.retriever=RetrievalAgent(self.store.collection,self.embedder,config.candidate_k)
        self.summarizer=EvidenceSummarizer(ollama_api_key,config.ollama_model,config.ollama_api_url)

    def ingest(self, raw_folder: str | Path, reset: bool = True) -> dict:
        docs=load_documents(raw_folder)
        if docs.empty: raise ValueError("No .jsonl, .json, or .csv input files found")
        docs,report=validate_documents(docs,self.config.stocks)
        chunks=chunk_documents(docs,self.config.chunk_size_words,self.config.overlap_words)
        if reset: self.store.reset(self.config.collection_name); self.retriever.collection=self.store.collection
        report["indexed_chunks"]=self.store.index(chunks,self.embedder)
        return report

    def retrieve_and_summarize(self,ticker,query,as_of_datetime,lookback_days=None,top_k=None):
        r=self.retriever.retrieve(ticker,query,as_of_datetime,lookback_days or self.config.default_lookback_days,top_k or self.config.top_k)
        return self.summarizer.summarize(r)
