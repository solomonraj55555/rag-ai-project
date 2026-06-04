from rank_bm25 import BM25Okapi
import json
import os

# Load corpus
with open(os.path.join(os.path.dirname(__file__), '..', 'data', 'corpus.json'), 'r', encoding='utf-8') as f:
    corpus = json.load(f)

class SparseRetriever:
    def __init__(self):
        self.corpus = corpus
        self.doc_ids = [doc["id"] for doc in corpus]
        self.tokenized_corpus = [doc["text"].lower().split() for doc in corpus]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int):
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        # get top_k indices sorted by score descending
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in top_indices:
            results.append({
                "id": self.doc_ids[idx],
                "title": self.corpus[idx]["title"],
                "text": self.corpus[idx]["text"],
                "score": float(scores[idx])
            })
        return results
