"""
Reciprocal Rank Fusion (RRF) Engine.
Merges rankings from BM25 lexical search and Dense Vector semantic search.
Formula: RRF_score(d) = sum(1 / (k + rank(d)))
"""

from collections import defaultdict
import math
from typing import Any, Dict, List, Optional, Sequence
from .jaccard import token_jaccard


def reciprocal_rank_fusion(
    bm25_results: List[Dict[str, Any]],
    vector_results: List[Dict[str, Any]],
    k: int = 60,
    top_n: int = 10,
    weight_bm25: float = 1.0,
    weight_vector: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    Combines lexical and vector rankings using Weighted Reciprocal Rank Fusion.
    Allows prioritizing lexical precision or semantic recall via weight_bm25 and weight_vector.
    """
    rrf_scores: Dict[str, float] = defaultdict(float)
    doc_details: Dict[str, Dict[str, Any]] = {}

    # 1. Process BM25 rankings
    for rank, item in enumerate(bm25_results, 1):
        doc_id = item["id"]
        rrf_scores[doc_id] += weight_bm25 * (1.0 / (k + rank))
        doc_details[doc_id] = item

    # 2. Process Vector rankings
    for rank, item in enumerate(vector_results, 1):
        doc_id = item["id"]
        rrf_scores[doc_id] += weight_vector * (1.0 / (k + rank))
        if doc_id not in doc_details:
            doc_details[doc_id] = item

    # Sort descending by RRF score
    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]

    results = []
    for rank, (doc_id, score) in enumerate(sorted_items, 1):
        info = doc_details[doc_id]
        results.append({
            "id": doc_id,
            "rrf_score": round(score, 6),
            "rank": rank,
            "text": info.get("text", ""),
            "metadata": info.get("metadata", {}),
        })

    return results


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def maximal_marginal_relevance(
    candidates: List[Dict[str, Any]],
    top_k: int = 10,
    lambda_mult: float = 0.5,
    score_key: str = "score",
    embeddings: Optional[Dict[str, Sequence[float]]] = None,
) -> List[Dict[str, Any]]:
    """
    Re-ranks search candidates using Maximal Marginal Relevance (Carbonell & Goldstein, 1998)
    to balance query relevance with result diversity:
        MMR = argmax [ lambda * Rel(d) - (1 - lambda) * max_{d_j in Selected} Sim(d, d_j) ]

    Uses dense vector cosine similarity when `embeddings` are provided, or falls back to
    lexical token Jaccard similarity on `text`.
    """
    if not (0.0 <= lambda_mult <= 1.0):
        raise ValueError(f"lambda_mult must be in [0.0, 1.0], got {lambda_mult}")
    if top_k <= 0 or not candidates:
        return []

    raw_scores = [float(item.get(score_key, item.get("rrf_score", 0.0))) for item in candidates]
    max_score = max(raw_scores)
    min_score = min(raw_scores)
    score_span = max_score - min_score

    def _norm_rel(idx: int) -> float:
        if score_span == 0.0:
            return 1.0
        return (raw_scores[idx] - min_score) / score_span

    def _pair_sim(idx_a: int, idx_b: int) -> float:
        doc_a = candidates[idx_a]
        doc_b = candidates[idx_b]
        id_a = doc_a.get("id", str(idx_a))
        id_b = doc_b.get("id", str(idx_b))
        if embeddings is not None and id_a in embeddings and id_b in embeddings:
            return _cosine_similarity(embeddings[id_a], embeddings[id_b])
        return token_jaccard(doc_a.get("text", ""), doc_b.get("text", ""))

    remaining = list(range(len(candidates)))
    selected_indices: List[int] = []
    results: List[Dict[str, Any]] = []

    target_count = min(top_k, len(candidates))
    while remaining and len(selected_indices) < target_count:
        best_idx = remaining[0]
        best_mmr = float("-inf")

        for idx in remaining:
            rel = _norm_rel(idx)
            if not selected_indices:
                redundancy = 0.0
            else:
                redundancy = max(_pair_sim(idx, sel_idx) for sel_idx in selected_indices)

            mmr_score = lambda_mult * rel - (1.0 - lambda_mult) * redundancy
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx

        selected_indices.append(best_idx)
        remaining.remove(best_idx)

        chosen = dict(candidates[best_idx])
        chosen["mmr_score"] = round(best_mmr, 6)
        chosen["rank"] = len(results) + 1
        results.append(chosen)

    return results
