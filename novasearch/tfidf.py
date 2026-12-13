"""
TF-IDF Vector Space Inverted Index & Cosine Scoring Engine for NovaSearch.
Implements smooth IDF weighting, optional sublinear TF scaling, and L2-normalized
cosine similarity ranking without external dependencies.
"""

from __future__ import annotations
from collections import Counter, defaultdict
import math
from typing import Any, Dict, List, Optional
from .tokenizer import tokenize


class TFIDFIndex:
    """In-memory TF-IDF inverted index with L2 cosine similarity scoring."""

    def __init__(self, sublinear_tf: bool = True, smooth_idf: bool = True) -> None:
        self.sublinear_tf = sublinear_tf
        self.smooth_idf = smooth_idf
        self.corpus_size = 0
        self.inverted_index: Dict[str, Dict[str, int]] = defaultdict(dict)
        self.doc_terms: Dict[str, Dict[str, int]] = {}
        self.docs: Dict[str, Dict[str, Any]] = {}

    def add_document(
        self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        if doc_id in self.docs:
            self.remove_document(doc_id)

        tokens = tokenize(text)
        tf_counts = Counter(tokens)
        self.doc_terms[doc_id] = dict(tf_counts)
        self.docs[doc_id] = {
            "id": doc_id,
            "text": text,
            "metadata": metadata or {},
        }
        for term, freq in tf_counts.items():
            self.inverted_index[term][doc_id] = freq
        self.corpus_size = len(self.docs)

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self.docs:
            return False
        for term in self.doc_terms.get(doc_id, {}):
            postings = self.inverted_index.get(term)
            if postings and doc_id in postings:
                del postings[doc_id]
                if not postings:
                    del self.inverted_index[term]
        del self.doc_terms[doc_id]
        del self.docs[doc_id]
        self.corpus_size = len(self.docs)
        return True

    def _tf_weight(self, tf: int) -> float:
        if tf <= 0:
            return 0.0
        if self.sublinear_tf:
            return 1.0 + math.log(tf)
        return float(tf)

    def _idf(self, term: str) -> float:
        df = len(self.inverted_index.get(term, {}))
        if self.smooth_idf:
            return math.log((1.0 + self.corpus_size) / (1.0 + df)) + 1.0
        if df == 0:
            return 0.0
        return math.log(self.corpus_size / df) + 1.0

    def _doc_norm(self, doc_id: str) -> float:
        total = 0.0
        for term, tf in self.doc_terms.get(doc_id, {}).items():
            w = self._tf_weight(tf) * self._idf(term)
            total += w * w
        return math.sqrt(total)

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        query_tokens = tokenize(query)
        if not query_tokens or self.corpus_size == 0 or top_k <= 0:
            return []

        q_counts = Counter(query_tokens)
        q_weights: Dict[str, float] = {}
        q_norm_sq = 0.0
        for term, tf in q_counts.items():
            if term not in self.inverted_index:
                continue
            w = self._tf_weight(tf) * self._idf(term)
            q_weights[term] = w
            q_norm_sq += w * w

        if not q_weights or q_norm_sq == 0.0:
            return []
        q_norm = math.sqrt(q_norm_sq)

        dot_products: Dict[str, float] = defaultdict(float)
        for term, q_w in q_weights.items():
            idf = self._idf(term)
            for doc_id, tf in self.inverted_index[term].items():
                d_w = self._tf_weight(tf) * idf
                dot_products[doc_id] += q_w * d_w

        scores: List[tuple[str, float]] = []
        for doc_id, dot in dot_products.items():
            d_norm = self._doc_norm(doc_id)
            if d_norm > 0.0:
                scores.append((doc_id, dot / (q_norm * d_norm)))

        scores.sort(key=lambda x: x[1], reverse=True)
        results: List[Dict[str, Any]] = []
        for rank, (doc_id, score) in enumerate(scores[:top_k], 1):
            doc = self.docs[doc_id]
            results.append(
                {
                    "id": doc_id,
                    "score": round(score, 6),
                    "rank": rank,
                    "text": doc["text"],
                    "metadata": doc["metadata"],
                }
            )
        return results
