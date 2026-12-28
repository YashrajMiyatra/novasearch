"""
Index Persistence & Snapshot Subsystem for NovaSearch.
Serializes BM25Index and NovaEngine (BM25 + VectorIndex) state to JSON files
for fast warm restarts without re-tokenizing or re-embedding corpora.
"""

from __future__ import annotations
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Dict

from .bm25 import BM25Index
from .engine import NovaEngine
from .vector_index import VectorIndex


_SCHEMA_VERSION = 1


class IndexSnapshot:
    """Handles deterministic JSON serialization and restoration of NovaSearch indices."""

    @staticmethod
    def _serialize_bm25(index: BM25Index) -> Dict[str, Any]:
        return {
            "k1": float(index.k1),
            "b": float(index.b),
            "corpus_size": int(index.corpus_size),
            "avg_doc_len": float(index.avg_doc_len),
            "inverted_index": {term: dict(postings) for term, postings in index.inverted_index.items()},
            "doc_lens": dict(index.doc_lens),
            "docs": dict(index.docs),
        }

    @staticmethod
    def _deserialize_bm25(payload: Dict[str, Any]) -> BM25Index:
        index = BM25Index(k1=float(payload["k1"]), b=float(payload["b"]))
        index.corpus_size = int(payload["corpus_size"])
        index.avg_doc_len = float(payload["avg_doc_len"])
        inv: Dict[str, Dict[str, int]] = defaultdict(dict)
        for term, postings in payload["inverted_index"].items():
            inv[str(term)] = {str(doc_id): int(freq) for doc_id, freq in postings.items()}
        index.inverted_index = inv
        index.doc_lens = {str(doc_id): int(length) for doc_id, length in payload["doc_lens"].items()}
        index.docs = {str(doc_id): dict(doc) for doc_id, doc in payload["docs"].items()}
        return index

    @classmethod
    def save_bm25(cls, index: BM25Index, filepath: str) -> int:
        """Writes BM25Index snapshot to a JSON file and returns the number of indexed documents."""
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "kind": "bm25",
            "bm25": cls._serialize_bm25(index),
        }
        Path(filepath).write_text(json.dumps(payload), encoding="utf-8")
        return index.corpus_size

    @classmethod
    def load_bm25(cls, filepath: str) -> BM25Index:
        """Restores a BM25Index from a saved JSON snapshot file."""
        payload = json.loads(Path(filepath).read_text(encoding="utf-8"))
        if payload.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError(f"Unsupported snapshot schema version: {payload.get('schema_version')}")
        if "bm25" not in payload:
            raise ValueError("Snapshot payload missing 'bm25' section")
        return cls._deserialize_bm25(payload["bm25"])

    @classmethod
    def save_engine(cls, engine: NovaEngine, filepath: str) -> int:
        """Writes full NovaEngine (BM25 + dense vectors) snapshot to JSON and returns doc count."""
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "kind": "engine",
            "bm25": cls._serialize_bm25(engine.bm25),
            "vector_index": {
                "vectors": {str(doc_id): [float(x) for x in vec] for doc_id, vec in engine.vector_index.vectors.items()},
            },
        }
        Path(filepath).write_text(json.dumps(payload), encoding="utf-8")
        return engine.bm25.corpus_size

    @classmethod
    def load_engine(cls, filepath: str) -> NovaEngine:
        """Restores a full NovaEngine (BM25Index and VectorIndex) from a JSON snapshot file."""
        payload = json.loads(Path(filepath).read_text(encoding="utf-8"))
        if payload.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError(f"Unsupported snapshot schema version: {payload.get('schema_version')}")
        bm25 = cls._deserialize_bm25(payload["bm25"])
        engine = NovaEngine(k1=bm25.k1, b=bm25.b)
        engine.bm25 = bm25

        vec_index = VectorIndex()
        vectors = payload.get("vector_index", {}).get("vectors", {})
        for doc_id, vec in vectors.items():
            vec_floats = [float(x) for x in vec]
            vec_index.vectors[str(doc_id)] = vec_floats
            vec_index.norms[str(doc_id)] = math.sqrt(sum(x * x for x in vec_floats))
        engine.vector_index = vec_index
        return engine
