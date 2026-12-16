"""
Faceted Aggregation Engine for NovaSearch.
Computes categorical value counts, numeric range buckets, and top-k facet breakdowns
over document metadata collections.
"""

from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class FacetAggregator:
    """Computes term and numeric range facets across search result or corpus documents."""

    def count_facets(
        self,
        docs: Iterable[Dict[str, Any]],
        fields: Sequence[str],
        top_k: Optional[int] = None,
    ) -> Dict[str, List[Tuple[Any, int]]]:
        """Counts distinct values (including multi-value lists) for each metadata field."""
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k must be positive when set, got {top_k}")
        counters: Dict[str, Counter] = {f: Counter() for f in fields}
        for doc in docs:
            meta = doc.get("metadata", doc)
            for field in fields:
                if field not in meta:
                    continue
                val = meta[field]
                if isinstance(val, (list, tuple, set)):
                    for item in val:
                        counters[field][item] += 1
                elif val is not None:
                    counters[field][val] += 1

        result: Dict[str, List[Tuple[Any, int]]] = {}
        for field in fields:
            items = sorted(counters[field].items(), key=lambda x: (-x[1], str(x[0])))
            result[field] = items[:top_k] if top_k is not None else items
        return result

    def range_facets(
        self,
        docs: Iterable[Dict[str, Any]],
        field: str,
        ranges: Sequence[Tuple[Optional[float], Optional[float], str]],
    ) -> List[Dict[str, Any]]:
        """
        Buckets numeric metadata values into half-open [low, high) intervals.
        Each range entry is (low, high, label) where low or high may be None.
        """
        counts = [0] * len(ranges)
        for doc in docs:
            meta = doc.get("metadata", doc)
            if field not in meta or meta[field] is None:
                continue
            try:
                val = float(meta[field])
            except (TypeError, ValueError):
                continue
            for idx, (low, high, _label) in enumerate(ranges):
                if low is not None and val < low:
                    continue
                if high is not None and val >= high:
                    continue
                counts[idx] += 1

        return [
            {"label": label, "low": low, "high": high, "count": count}
            for (low, high, label), count in zip(ranges, counts)
        ]

    def filter_by_facets(
        self,
        docs: Iterable[Dict[str, Any]],
        selections: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Filters documents matching all selected facet values (supports list containment)."""
        matched: List[Dict[str, Any]] = []
        for doc in docs:
            meta = doc.get("metadata", doc)
            ok = True
            for field, target in selections.items():
                if field not in meta:
                    ok = False
                    break
                val = meta[field]
                if isinstance(val, (list, tuple, set)):
                    if target not in val:
                        ok = False
                        break
                elif val != target:
                    ok = False
                    break
            if ok:
                matched.append(doc)
        return matched
