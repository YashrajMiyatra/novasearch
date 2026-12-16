import unittest
from novasearch import BM25LIndex


class TestBM25L(unittest.TestCase):
    def setUp(self):
        self.index = BM25LIndex(k1=1.5, b=0.75, delta=0.5)
        self.index.add_document("d1", "FastAPI async Python web API framework")
        self.index.add_document(
            "d2",
            "Python systems programming guide covering networking, memory pools, and FastAPI services across distributed clusters with extensive explanations",
        )
        self.index.add_document("d3", "Redis in-memory database cache")

    def test_ranking_and_positive_scores(self):
        results = self.index.search("FastAPI Python", top_k=3)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["id"], "d1")
        self.assertGreater(results[0]["score"], results[1]["score"])
        self.assertGreater(results[1]["score"], 0.0)

    def test_edge_cases(self):
        self.assertEqual(self.index.search(""), [])
        self.assertEqual(self.index.search("FastAPI", top_k=0), [])
        self.assertEqual(self.index.search("nonexistentxyz"), [])


if __name__ == "__main__":
    unittest.main()
