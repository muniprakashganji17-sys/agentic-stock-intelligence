import json
import re
import requests

class EvidenceSummarizer:
    def __init__(self, api_key: str | None = None, model: str = "gemma4:31b", api_url: str = "https://ollama.com/api/chat"):
        self.api_key, self.model, self.api_url = api_key, model, api_url

    @staticmethod
    def fallback(result: dict) -> dict:
        if not result["evidence"]:
            return {**result,"summary":"Insufficient reliable evidence.","events":[],"conflicting_evidence":[],"insufficient_evidence":True,"summarizer":"extractive_fallback","warning":"Academic prototype. Not investment advice."}
        events=[{"description":e["short_quote"].split(".")[0].strip()+".","citations":[e["citation_id"]]} for e in result["evidence"]]
        summary=" ".join(f"{x['description']} [{x['citations'][0]}]" for x in events[:3])
        return {**result,"summary":summary,"events":events,"conflicting_evidence":[],"insufficient_evidence":False,"summarizer":"extractive_fallback","warning":"Academic prototype. Not investment advice."}

    @staticmethod
    def _parse_json(text: str) -> dict:
        cleaned=re.sub(r"^```json\s*|\s*```$","",text.strip(),flags=re.I|re.S)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match=re.search(r"\{.*\}",cleaned,flags=re.S)
            if not match: raise
            return json.loads(match.group(0))

    def summarize(self, result: dict) -> dict:
        if not self.api_key or not result["evidence"]:
            return self.fallback(result)
        evidence="\n\n".join(f"CITATION {e['citation_id']} | DATE {e['published_at']} | {e['short_quote']}" for e in result["evidence"])
        prompt=("Return valid JSON only with keys summary, events, conflicting_evidence, insufficient_evidence. "
                "Each event must have description and citations. Use only supplied evidence. Do not provide investment advice. "
                "If evidence is insufficient, set insufficient_evidence to true.\n"
                f"Ticker: {result['ticker']}\nQuestion: {result['query']}\nEvidence:\n{evidence}")
        try:
            response=requests.post(self.api_url,headers={"Authorization":f"Bearer {self.api_key}","Content-Type":"application/json"},json={"model":self.model,"messages":[{"role":"system","content":"You are an evidence-grounded financial event summarizer."},{"role":"user","content":prompt}],"format":"json","stream":False,"options":{"temperature":0}},timeout=180)
            response.raise_for_status()
            parsed=self._parse_json(response.json()["message"]["content"])
            return {**result,**parsed,"summarizer":"ollama_cloud","warning":"Academic prototype. Not investment advice."}
        except Exception as exc:
            fallback=self.fallback(result)
            fallback["llm_error"]=str(exc)[:300]
            return fallback
