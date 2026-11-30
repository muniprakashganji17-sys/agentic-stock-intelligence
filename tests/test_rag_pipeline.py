import pandas as pd
from src.rag.chunking import chunk_text, chunk_documents
from src.rag.validator import validate_documents
from src.rag.retrieve import RetrievalAgent

class FakeEmbedder:
    def encode(self,texts): return [[1.0,0.0] for _ in texts]
class FakeCollection:
    def count(self): return 2
    def query(self,**kwargs):
        return {"ids":[["OLD_CHUNK_0000","FUTURE_CHUNK_0000"]],"documents":[["valid evidence","future evidence"]],"metadatas":[[{"document_id":"OLD","ticker":"AAPL","title":"Old","published_at":"2025-01-10T10:00:00Z","source_url":"https://example.com/old","is_synthetic":False},{"document_id":"FUTURE","ticker":"AAPL","title":"Future","published_at":"2025-02-10T10:00:00Z","source_url":"https://example.com/future","is_synthetic":False}]],"distances":[[0.1,0.1]]}

def sample_df():
    return pd.DataFrame([{"document_id":"D1","ticker":"aapl","company_name":"Apple","source_type":"NEWS","document_type":"news","title":"T","published_at":"2025-01-10T10:00:00Z","source_url":"https://example.com","full_text":"one two three four five six","is_synthetic":False}])

def test_chunking_overlap(): assert chunk_text("one two three four five six",4,1)==["one two three four","four five six"]
def test_validation_and_chunk_metadata():
    clean, report=validate_documents(sample_df(),("AAPL",)); chunks=chunk_documents(clean,4,1)
    assert report["accepted"]==1 and chunks.iloc[0]["citation_id"]=="D1_CHUNK_0000"
def test_future_evidence_excluded():
    agent=RetrievalAgent(FakeCollection(),FakeEmbedder(),5); result=agent.retrieve("AAPL","events","2025-01-31T21:00:00Z",30,5)
    assert [x["doc_id"] for x in result["evidence"]]==["OLD"]
from src.rag.summarizer import EvidenceSummarizer

def test_ollama_json_parser():
    parsed=EvidenceSummarizer._parse_json('```json\n{"summary":"ok","events":[],"conflicting_evidence":[],"insufficient_evidence":false}\n```')
    assert parsed["summary"]=="ok"

def test_summarizer_no_evidence_fallback():
    out=EvidenceSummarizer(api_key=None).summarize({"ticker":"AAPL","query":"q","as_of_datetime":"2025-01-01T00:00:00+00:00","lookback_days":30,"evidence":[]})
    assert out["insufficient_evidence"] is True
