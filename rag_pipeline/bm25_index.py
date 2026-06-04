from rank_bm25 import BM25Okapi
import pickle

def build_bm25_index(chunks):
    tokenized_chunks = [chunk.split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    return bm25

if __name__ == "__main__":
    # Load chunks from previous step
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    print(f"Loaded {len(chunks)} chunks.")
    
    bm25 = build_bm25_index(chunks)
    
    # Save BM25 index
    with open("bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print("BM25 index saved to bm25.pkl")