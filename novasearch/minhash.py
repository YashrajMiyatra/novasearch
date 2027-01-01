"""
MinHash near-duplicate document estimation for NovaSearch.
Zero external dependencies required.
"""

import hashlib
from typing import Dict, List, Optional, Sequence, Set


class MinHashDeduplicator:
    """Computes k-shingle MinHash signatures and estimates Jaccard similarity."""

    def __init__(
        self,
        num_perm: int = 64,
        shingle_size: int = 3,
        threshold: float = 0.5,
    ) -> None:
        if num_perm < 1:
            raise ValueError(f"num_perm must be >= 1, got {num_perm}")
        if shingle_size < 1:
            raise ValueError(f"shingle_size must be >= 1, got {shingle_size}")
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")
        self.num_perm = num_perm
        self.shingle_size = shingle_size
        self.threshold = float(threshold)
        self._signatures: Dict[str, List[int]] = {}

    def _shingles(self, text: str) -> Set[str]:
        normalized = " ".join(text.lower().split())
        if not normalized:
            return set()
        if len(normalized) <= self.shingle_size:
            return {normalized}
        return {
            normalized[i : i + self.shingle_size]
            for i in range(len(normalized) - self.shingle_size + 1)
        }

    @staticmethod
    def _hash_shingle(seed: int, shingle: str) -> int:
        payload = f"{seed}:{shingle}".encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        return int.from_bytes(digest, "big")

    def signature(self, text: str) -> List[int]:
        """Compute the MinHash signature list of length num_perm for text."""
        shingles = self._shingles(text)
        if not shingles:
            return []
        return [
            min(self._hash_shingle(seed, sh) for sh in shingles)
            for seed in range(self.num_perm)
        ]

    @staticmethod
    def estimate_similarity(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
        """Estimate Jaccard similarity from two MinHash signatures."""
        if not sig_a or not sig_b:
            return 0.0
        if len(sig_a) != len(sig_b):
            raise ValueError(
                f"Signatures must have matching lengths, got {len(sig_a)} and {len(sig_b)}"
            )
        matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
        return matches / len(sig_a)

    def add(self, doc_id: str, text: str) -> List[int]:
        """Index a document's MinHash signature and return it."""
        sig = self.signature(text)
        self._signatures[doc_id] = sig
        return sig

    def remove(self, doc_id: str) -> bool:
        """Remove an indexed document signature if present."""
        return self._signatures.pop(doc_id, None) is not None

    def find_similar(
        self,
        text: str,
        threshold: Optional[float] = None,
    ) -> List[str]:
        """Return indexed doc_ids with estimated Jaccard similarity >= threshold."""
        min_sim = self.threshold if threshold is None else threshold
        sig = self.signature(text)
        if not sig:
            return []
        return [
            doc_id
            for doc_id, stored in self._signatures.items()
            if self.estimate_similarity(sig, stored) >= min_sim
        ]

    def is_duplicate(self, text: str, threshold: Optional[float] = None) -> bool:
        """Return True if any indexed document exceeds the similarity threshold."""
        return bool(self.find_similar(text, threshold=threshold))

    def __len__(self) -> int:
        return len(self._signatures)
