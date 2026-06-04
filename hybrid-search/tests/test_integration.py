import pytest
import time
import numpy as np

@pytest.mark.asyncio
async def test_search_basic(client):
    resp = await client.post("/search", json={"query": "neural networks"})
    assert resp.status_code == 200
    data = resp.json()
    assert "results" in data
    assert len(data["results"]) <= 10
    assert data["results"][0]["score"] > 0

@pytest.mark.asyncio
async def test_search_empty_query(client):
    resp = await client.post("/search", json={"query": ""})
    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 0

@pytest.mark.asyncio
async def test_search_top_k(client):
    for k in [1, 5, 20]:
        resp = await client.post("/search", json={"query": "FAISS", "top_k": k})
        assert len(resp.json()["results"]) == min(k, 10)

@pytest.mark.asyncio
async def test_response_structure(client):
    resp = await client.post("/search", json={"query": "docker"})
    item = resp.json()["results"][0]
    assert set(item.keys()) == {"id", "title", "text", "score"}
    assert isinstance(item["score"], (int, float))

@pytest.mark.asyncio
async def test_p95_latency(client):
    latencies = []
    for _ in range(30):
        start = time.perf_counter()
        await client.post("/search", json={"query": "fast performance"})
        latencies.append((time.perf_counter() - start) * 1000)
    p95 = np.percentile(latencies, 95)
    assert p95 < 800, f"p95 latency {p95:.2f}ms >= 800ms"

@pytest.mark.asyncio
async def test_search_with_weights(client):
    resp = await client.post("/search", json={
        "query": "graph database",
        "weights": {"dense": 0.5, "sparse": 0.3, "graph": 0.2}
    })
    assert resp.status_code == 200

@pytest.mark.asyncio
async def test_query_with_special_chars(client):
    resp = await client.post("/search", json={"query": "AI & ML!"})
    assert resp.status_code == 200

@pytest.mark.asyncio
async def test_nonexistent_word(client):
    resp = await client.post("/search", json={"query": "xyzabc123"})
    assert resp.json()["results"] == []

@pytest.mark.asyncio
async def test_large_top_k(client):
    resp = await client.post("/search", json={"query": "search", "top_k": 100})
    assert len(resp.json()["results"]) <= 10
