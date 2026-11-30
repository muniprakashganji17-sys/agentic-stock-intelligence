from dataclasses import dataclass, field
from pathlib import Path

@dataclass(frozen=True)
class RAGConfig:
    stocks: tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "JPM", "XOM")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    collection_name: str = "stock_event_documents_v1"
    chunk_size_words: int = 350
    overlap_words: int = 50
    candidate_k: int = 25
    top_k: int = 5
    default_lookback_days: int = 30
    ollama_model: str = "gemma4:31b"
    ollama_api_url: str = "https://ollama.com/api/chat"
    project_root: Path = field(default_factory=lambda: Path("/content/drive/MyDrive/Agentic_Stock_Intelligence"))

    def validate(self) -> None:
        if self.chunk_size_words <= 0:
            raise ValueError("chunk_size_words must be positive")
        if not 0 <= self.overlap_words < self.chunk_size_words:
            raise ValueError("overlap_words must be >= 0 and smaller than chunk_size_words")
        if self.top_k <= 0 or self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be >= top_k > 0")
