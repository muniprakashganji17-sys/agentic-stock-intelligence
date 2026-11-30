from pathlib import Path
import pandas as pd

class ChromaVectorStore:
    def __init__(self, path: str | Path, collection_name: str):
        import chromadb
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(collection_name, metadata={"hnsw:space": "cosine"})

    def reset(self, collection_name: str) -> None:
        try: self.client.delete_collection(collection_name)
        except Exception: pass
        self.collection = self.client.get_or_create_collection(collection_name, metadata={"hnsw:space": "cosine"})

    def index(self, chunks: pd.DataFrame, embedder, batch_size: int = 32) -> int:
        for start in range(0, len(chunks), batch_size):
            batch = chunks.iloc[start:start+batch_size]
            texts = batch["chunk_text"].astype(str).tolist()
            vectors = embedder.encode(texts)
            metadata=[]
            for _, r in batch.iterrows():
                metadata.append({"document_id":str(r.document_id),"ticker":str(r.ticker),"company_name":str(r.company_name),"source_type":str(r.source_type),"document_type":str(r.document_type),"title":str(r.title),"published_at":str(r.published_at),"source_url":str(r.source_url),"chunk_number":int(r.chunk_number),"is_synthetic":bool(r.is_synthetic),"accession_number":str(r.accession_number)})
            self.collection.upsert(ids=batch["citation_id"].tolist(), documents=texts, embeddings=vectors, metadatas=metadata)
        return self.collection.count()
