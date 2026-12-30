"""
SimHash near-duplicate document detection for NovaSearch.
Zero external dependencies required.
"""

from collections import Counter
import hashlib
from typing import Dict, List, Optional

from .tokenizer import tokenize


class SimHashDeduplicator:
    """Computes compact SimHash fingerprints and detects near-duplicate texts via Hamming distance."""

    def __init__(self, hash_bits: int = 64, max_hamming: int = 3) -> None:
        if hash_bits < 1 or hash_bits > 256:
            raise ValueError(f"hash_bits must be between 1 and 256, got {hash_bits}")
        if max_hamming < 0 or max_hamming > hash_bits:
            raise ValueError(f"max_hamming must be in [0, {hash_bits}], got {max_hamming}")
        self.hash_bits = hash_bits
        self.max_hamming = max_hamming
        self._fingerprints: Dict[str, int] = {}

    def _hash_token(self, token: str) -> int:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        val = int.from_bytes(digest, "big")
        mask = (1 << self.hash_bits) - 1
        return val & mask

    def fingerprint(self, text: str) -> int:
        """Compute the SimHash bitmask for text using term-frequency weighting."""
        tokens = tokenize(text, remove_stopwords=False, stem=False)
        if not tokens:
            return 0
        weights = Counter(tokens)
        bit_scores = [0] * self.hash_bits
        for token, weight in weights.items():
            h = self._hash_token(token)
            for bit in range(self.hash_bits):
                if (h >> bit) & 1:
                    bit_scores[bit] += weight
                else:
                    bit_scores[bit] -= weight
        fp = 0
        for bit, score in enumerate(bit_scores):
            if score > 0:
                fp |= 1 << bit
        return fp

    @staticmethod
    def hamming_distance(fp_a: int, fp_b: int) -> int:
        """Return the bitwise Hamming distance between two integer fingerprints."""
        return bin(fp_a ^ fp_b).count("1")

    def add(self, doc_id: str, text: str) -> int:
        """Index a document's SimHash fingerprint and return it."""
        fp = self.fingerprint(text)
        self._fingerprints[doc_id] = fp
        return fp

    def remove(self, doc_id: str) -> bool:
        """Remove a document fingerprint if present."""
        return self._fingerprints.pop(doc_id, None) is not None

    def find_near_duplicates(
        self,
        text: str,
        max_hamming: Optional[int] = None,
    ) -> List[str]:
        """Return indexed doc_ids within max_hamming bits of text's SimHash."""
        threshold = self.max_hamming if max_hamming is None else max_hamming
        target_fp = self.fingerprint(text)
        return [
            doc_id
            for doc_id, fp in self._fingerprints.items()
            if self.hamming_distance(target_fp, fp) <= threshold
        ]

    def is_duplicate(self, text: str, max_hamming: Optional[int] = None) -> bool:
        """Return True if any indexed document is a near-duplicate of text."""
        return bool(self.find_near_duplicates(text, max_hamming=max_hamming))

    def __len__(self) -> int:
        return len(self._fingerprints)
