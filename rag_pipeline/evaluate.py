import pickle
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from rrf import reciprocal_rank_fusion

# Load assets
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)
index = faiss.read_index("faiss.index")
model = pickle.load(open("model.pkl", "rb"))
with open("bm25.pkl", "rb") as f:
    bm25 = pickle.load(f)

def retrieve_dense(query, top_k=10):
    q_emb = model.encode([query]).astype('float32')
    faiss.normalize_L2(q_emb)
    _, indices = index.search(q_emb, top_k)
    return indices[0]

def retrieve_sparse(query, top_k=10):
    tokens = query.split()
    scores = bm25.get_scores(tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return top_indices

def retrieve_rrf(query, top_k=10, k_rrf=60):
    dense_ranks = retrieve_dense(query, top_k=20)
    sparse_ranks = retrieve_sparse(query, top_k=20)
    combined = reciprocal_rank_fusion([dense_ranks, sparse_ranks], k=k_rrf)
    return combined[:top_k]

def mean_reciprocal_rank(retrieved_list, relevant_id):
    for rank, doc_id in enumerate(retrieved_list, start=1):
        if doc_id == relevant_id:
            return 1.0 / rank
    return 0.0

# Load ground truth
df_gt = pd.read_csv("ground_truth.csv")
print(f"Loaded {len(df_gt)} ground truth questions.")

mrr_dense, mrr_sparse, mrr_rrf = [], [], []

for _, row in df_gt.iterrows():
    q = row["question"]
    rel_id = row["relevant_chunk_id"]
    mrr_dense.append(mean_reciprocal_rank(retrieve_dense(q, 10), rel_id))
    mrr_sparse.append(mean_reciprocal_rank(retrieve_sparse(q, 10), rel_id))
    mrr_rrf.append(mean_reciprocal_rank(retrieve_rrf(q, 10), rel_id))

mrr_d = np.mean(mrr_dense)
mrr_s = np.mean(mrr_sparse)
mrr_r = np.mean(mrr_rrf)

print(f"MRR (Dense): {mrr_d:.4f}")
print(f"MRR (BM25): {mrr_s:.4f}")
print(f"MRR (RRF): {mrr_r:.4f}")

best = max(mrr_d, mrr_s)
improvement = (mrr_r - best) / best * 100
print(f"Improvement over best single: {improvement:.2f}%")
if improvement >= 5:
    print("✓ Acceptance criteria met: RRF beats best single retriever by >=5% MRR.")
else:
    print("✗ Not yet met. Try adjusting chunk size, overlap, or RRF k.")