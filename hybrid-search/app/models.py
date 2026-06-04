from pydantic import BaseModel
from typing import Optional, List, Dict, Any

class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 10
    weights: Optional[Dict[str, float]] = None  # e.g. {"dense":0.4, "sparse":0.4, "graph":0.2}

class SearchResult(BaseModel):
    id: str
    title: str
    text: str
    score: float

class SearchResponse(BaseModel):
    results: List[SearchResult]
    total_time_ms: float
