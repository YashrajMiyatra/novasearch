"""
Corpus & Index Diagnostics for NovaSearch.
Provides vocabulary cardinality, token statistics, top-DF terms, and query OOV analysis.
"""

from __future__ import annotations
from typing import Any, Dict, List, Tuple

from .bm25 import BM25Index
from .engine import NovaEngine
from .tokenizer import tokenize


class CorpusStats:
    """Computes diagnostic metrics over indexed BM25Index and NovaEngine corpora."""

    @staticmethod
    def inspect_bm25(index: BM25Index, top_n: int = 10) -> Dict[str, Any]:
        """Summarizes corpus size, vocabulary size, total tokens, avg length, and top DF terms."""
        if top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {top_n}")
        vocab_size = len(index.inverted_index)
        total_tokens = sum(index.doc_lens.values())
        top_terms: List[Tuple[str, int]] = sorted(
            ((term, len(postings)) for term, postings in index.inverted_index.items()),
            key=lambda kv: (-kv[1], kv[0]),
        )[:top_n]
        return {
            "corpus_size": index.corpus_size,
            "vocab_size": vocab_size,
            "total_tokens": total_tokens,
            "avg_doc_len": round(index.avg_doc_len, 4),
            "top_terms": top_terms,
        }

    @staticmethod
    def query_oov_rate(index: BM25Index, query: str) -> float:
        """Returns fraction of query tokens missing from the BM25 vocabulary in [0.0, 1.0]."""
        tokens = tokenize(query)
        if not tokens:
            return 0.0
        oov = sum(1 for t in tokens if t not in index.inverted_index)
        return oov / len(tokens)

    @classmethod
    def inspect_engine(cls, engine: NovaEngine, top_n: int = 10) -> Dict[str, Any]:
        """Summarizes both lexical BM25 stats and dense VectorIndex coverage."""
        stats = cls.inspect_bm25(engine.bm25, top_n=top_n)
        dims = {len(v) for v in engine.vector_index.vectors.values()}
        stats["vector_count"] = len(engine.vector_index.vectors)
        stats["vector_dims"] = sorted(dims)
        return stats
