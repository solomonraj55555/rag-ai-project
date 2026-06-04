import time
import asyncio
from fastapi import FastAPI, HTTPException
from app.models import SearchRequest, SearchResponse, SearchResult
from app.retrievers.dense import DenseRetriever
from app.retrievers.sparse import SparseRetriever
from app.retrievers.graph import GraphRetriever
from app.fusion import reciprocal_rank_fusion
from app.reranker import Reranker
from app.config import settings

app = FastAPI(title="Hybrid Search Microservice")

# Global components
dense_ret = DenseRetriever()
sparse_ret = SparseRetriever()
graph_ret = GraphRetriever()
reranker = Reranker()

@app.on_event("startup")
async def startup():
    await graph_ret.connect()

@app.on_event("shutdown")
async def shutdown():
    await graph_ret.close()

@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    start_time = time.perf_counter()
    top_k_per = settings.TOP_K_PER_RETRIEVER
    # Run retrievers concurrently
    dense_task = asyncio.to_thread(dense_ret.search, req.query, top_k_per)
    sparse_task = asyncio.to_thread(sparse_ret.search, req.query, top_k_per)
    graph_task = graph_ret.search(req.query, top_k_per)
    dense_results, sparse_results, graph_results = await asyncio.gather(
        dense_task, sparse_task, graph_task
    )
    # Fusion
    fused = reciprocal_rank_fusion([dense_results, sparse_results, graph_results])
    # Rerank
    reranked = reranker.rerank(req.query, fused, req.top_k)
    elapsed = (time.perf_counter() - start_time) * 1000
    return SearchResponse(
        results=[SearchResult(**r) for r in reranked],
        total_time_ms=round(elapsed, 2)
    )
