import unittest
from novasearch import FacetAggregator


class TestFacetAggregator(unittest.TestCase):
    def setUp(self):
        self.agg = FacetAggregator()
        self.docs = [
            {"id": "1", "metadata": {"lang": "python", "tags": ["ml", "nlp"], "year": 2022}},
            {"id": "2", "metadata": {"lang": "python", "tags": ["web"], "year": 2024}},
            {"id": "3", "metadata": {"lang": "rust", "tags": ["systems", "nlp"], "year": 2024}},
            {"id": "4", "metadata": {"lang": "go", "tags": ["systems"], "year": 2019}},
        ]

    def test_count_facets_and_top_k(self):
        counts = self.agg.count_facets(self.docs, ["lang", "tags"], top_k=2)
        self.assertEqual(counts["lang"], [("python", 2), ("go", 1)])
        self.assertEqual(counts["tags"], [("nlp", 2), ("systems", 2)])

    def test_range_facets_and_filtering(self):
        buckets = self.agg.range_facets(
            self.docs,
            "year",
            [(None, 2020, "<2020"), (2020, 2024, "2020-2023"), (2024, None, "2024+")],
        )
        self.assertEqual([b["count"] for b in buckets], [1, 1, 2])

        filtered = self.agg.filter_by_facets(self.docs, {"lang": "python", "tags": "nlp"})
        self.assertEqual([d["id"] for d in filtered], ["1"])

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.agg.count_facets(self.docs, ["lang"], top_k=0)


if __name__ == "__main__":
    unittest.main()
