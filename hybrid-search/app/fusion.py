from collections import defaultdict

def reciprocal_rank_fusion(results_list, k=60):
    """
    results_list: list of lists of dicts, each dict must have 'id' and 'score'
    Returns fused list sorted by RRF score.
    """
    rrf_scores = defaultdict(float)
    for results in results_list:
        for rank, item in enumerate(results, start=1):
            rrf_scores[item["id"]] += 1.0 / (k + rank)
    # merge metadata from any result (they all contain same id fields)
    id_to_item = {item["id"]: item for results in results_list for item in results}
    fused = []
    for doc_id, rrf in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
        item = id_to_item[doc_id].copy()
        item["score"] = rrf
        fused.append(item)
    return fused
