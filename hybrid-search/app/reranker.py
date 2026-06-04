from sentence_transformers import CrossEncoder
from app.config import settings

class Reranker:
    def __init__(self):
        self.model = CrossEncoder(settings.CROSS_ENCODER_MODEL)

    def rerank(self, query: str, candidates: list, top_k: int):
        if not candidates:
            return []
        pairs = [(query, cand["text"]) for cand in candidates]
        scores = self.model.predict(pairs)
        for cand, score in zip(candidates, scores):
            cand["score"] = float(score)
        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:top_k]
