import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from app.config import settings
import json
import os

# Load corpus
with open(os.path.join(os.path.dirname(__file__), '..', 'data', 'corpus.json'), 'r', encoding='utf-8') as f:
    corpus = json.load(f)

class DenseRetriever:
    def __init__(self):
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.corpus = corpus
        self.doc_ids = [doc["id"] for doc in corpus]
        self.doc_texts = [doc["text"] for doc in corpus]
        self._build_index()

    def _build_index(self):
        embeddings = self.model.encode(self.doc_texts, show_progress_bar=False)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # inner product = cosine for normalized vectors
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int):
        q_emb = self.model.encode([query])
        faiss.normalize_L2(q_emb)
        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1:
                results.append({
                    "id": self.doc_ids[idx],
                    "title": self.corpus[idx]["title"],
                    "text": self.doc_texts[idx],
                    "score": float(score)
                })
        return results
