import unittest
from novasearch import PhraseIndex


class TestPhraseIndex(unittest.TestCase):
    def setUp(self):
        self.index = PhraseIndex()
        self.index.add_document("d1", "Build an in-memory vector search engine in Python")
        self.index.add_document("d2", "Vector semantic search engine with dense embeddings")
        self.index.add_document("d3", "Search the vector space model")

    def test_exact_phrase_search(self):
        results = self.index.search("vector search engine", slop=0)
        self.assertEqual([r["id"] for r in results], ["d1"])
        self.assertEqual(results[0]["matches"], 1)

    def test_proximity_slop_search(self):
        # "vector ... search engine" in d2 has 1 word ("semantic") between "vector" and "search"
        results = self.index.search("vector search engine", slop=1)
        self.assertEqual([r["id"] for r in results], ["d1", "d2"])
        self.assertGreater(results[0]["score"], results[1]["score"])

    def test_remove_document_and_validation(self):
        self.assertTrue(self.index.remove_document("d1"))
        self.assertEqual(self.index.search("vector search engine", slop=0), [])
        with self.assertRaises(ValueError):
            self.index.search("vector", slop=-1)


if __name__ == "__main__":
    unittest.main()
