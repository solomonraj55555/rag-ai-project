from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

def build_faiss_index(chunks, model_name="BAAI/bge-small-en"):
    model = SentenceTransformer(model_name)
    print("Encoding chunks...")
    embeddings = model.encode(chunks, show_progress_bar=True)
    embeddings = np.array(embeddings).astype('float32')
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, embeddings, model

if __name__ == "__main__":
    # Load chunks from chunks.txt
    with open("chunks.txt", "r", encoding="utf-8") as f:
        content = f.read()
    chunks = []
    for part in content.split("CHUNK "):
        if part.strip():
            lines = part.split("\n", 1)
            if len(lines) > 1:
                chunks.append(lines[1].strip())
    print(f"Loaded {len(chunks)} chunks.")
    
    index, embeddings, model = build_faiss_index(chunks)
    
    # Save for later
    faiss.write_index(index, "faiss.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Saved faiss.index, chunks.pkl, model.pkl")