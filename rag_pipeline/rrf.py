def reciprocal_rank_fusion(ranked_lists, k=60):
    """
    Combine multiple ranked lists using RRF.
    ranked_lists: list of lists, each containing document indices in rank order.
    Returns: list of combined indices sorted by RRF score descending.
    """
    scores = {}
    for rank_list in ranked_lists:
        for rank, doc_id in enumerate(rank_list, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank)
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in sorted_items]

if __name__ == "__main__":
    # Example test
    dense = [2, 5, 0, 8, 3]
    sparse = [5, 2, 9, 0, 7]
    combined = reciprocal_rank_fusion([dense, sparse])
    print("RRF combined order:", combined)