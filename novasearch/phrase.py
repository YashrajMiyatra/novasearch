"""
Positional Inverted Index & Phrase Proximity Search for NovaSearch.
Supports exact contiguous phrase queries (slop=0) as well as ordered/sloppy
proximity matching within a maximum token gap threshold.
"""

from __future__ import annotations
from collections import defaultdict
import re
from typing import Any, Dict, List, Optional


def _raw_terms(text: str) -> List[str]:
    """Extracts lowercased alphanumeric terms preserving exact positional offsets."""
    return re.findall(r"\b[a-zA-Z0-9_-]+\b", text.lower())


class PhraseIndex:
    """Positional inverted index for exact phrase and proximity-slop search."""

    def __init__(self) -> None:
        # postings[term][doc_id] = sorted list of 0-based token positions
        self.postings: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.docs: Dict[str, Dict[str, Any]] = {}

    def add_document(
        self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        if doc_id in self.docs:
            self.remove_document(doc_id)

        positions_by_term: Dict[str, List[int]] = defaultdict(list)
        for pos, term in enumerate(_raw_terms(text)):
            positions_by_term[term].append(pos)

        for term, pos_list in positions_by_term.items():
            self.postings[term][doc_id] = pos_list

        self.docs[doc_id] = {
            "id": doc_id,
            "text": text,
            "metadata": metadata or {},
        }

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self.docs:
            return False
        empty_terms = []
        for term, doc_map in self.postings.items():
            if doc_id in doc_map:
                del doc_map[doc_id]
                if not doc_map:
                    empty_terms.append(term)
        for term in empty_terms:
            del self.postings[term]
        del self.docs[doc_id]
        return True

    def _find_phrase_spans(
        self, query_terms: List[str], doc_id: str, slop: int
    ) -> List[int]:
        """Returns minimum positional span widths matching ordered query_terms within slop."""
        pos_lists = [self.postings[t][doc_id] for t in query_terms]
        if len(pos_lists) == 1:
            return [0 for _ in pos_lists[0]]

        spans: List[int] = []
        for start_pos in pos_lists[0]:
            curr_pos = start_pos
            matched = True
            for next_positions in pos_lists[1:]:
                # Find earliest position strictly after curr_pos within allowed gap (1 + slop)
                found: Optional[int] = None
                for p in next_positions:
                    gap = p - curr_pos - 1
                    if gap >= 0 and gap <= slop:
                        found = p
                        break
                    if p - curr_pos - 1 > slop:
                        break
                if found is None:
                    matched = False
                    break
                curr_pos = found
            if matched:
                spans.append(curr_pos - start_pos)
        return spans

    def search(
        self, phrase: str, slop: int = 0, top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Finds documents matching `phrase` in order with at most `slop` intervening tokens
        between consecutive phrase terms.
        """
        if slop < 0:
            raise ValueError("slop must be non-negative")
        query_terms = _raw_terms(phrase)
        if not query_terms or top_k <= 0 or not self.docs:
            return []

        if any(t not in self.postings for t in query_terms):
            return []

        candidate_docs = set(self.postings[query_terms[0]].keys())
        for t in query_terms[1:]:
            candidate_docs &= set(self.postings[t].keys())

        scored: List[tuple[str, float, int]] = []
        for doc_id in candidate_docs:
            spans = self._find_phrase_spans(query_terms, doc_id, slop=slop)
            if not spans:
                continue
            # Tighter spans and higher match counts rank higher
            min_span = min(spans)
            tightness = 1.0 / (1.0 + (min_span - (len(query_terms) - 1)))
            score = len(spans) * tightness
            scored.append((doc_id, score, len(spans)))

        scored.sort(key=lambda x: x[1], reverse=True)
        results: List[Dict[str, Any]] = []
        for rank, (doc_id, score, hits) in enumerate(scored[:top_k], 1):
            doc = self.docs[doc_id]
            results.append(
                {
                    "id": doc_id,
                    "score": round(score, 6),
                    "matches": hits,
                    "rank": rank,
                    "text": doc["text"],
                    "metadata": doc["metadata"],
                }
            )
        return results
