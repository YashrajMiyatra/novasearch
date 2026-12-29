import unittest
from novasearch import BM25FIndex


class TestBM25FMutations(unittest.TestCase):
    def test_bm25f_delete_and_update_clean_postings(self):
        idx = BM25FIndex()
        idx.add_document("d1", {"title": "legacy api", "body": "deprecated endpoint"})
        idx.add_document("d2", {"title": "vector engine", "body": "dense cosine search"})

        idx.update_document("d1", {"title": "hybrid search", "body": "bm25 ranking"}, {"v": 2})
        self.assertNotIn("legacy", idx.inverted_index)
        self.assertEqual(idx.corpus_size, 2)

        hits = idx.search("hybrid", top_k=2)
        self.assertEqual(hits[0]["id"], "d1")
        self.assertEqual(hits[0]["metadata"], {"v": 2})

        self.assertTrue(idx.delete_document("d1"))
        self.assertFalse(idx.delete_document("missing"))
        self.assertEqual(idx.corpus_size, 1)
        self.assertEqual(idx.search("hybrid", top_k=2), [])


if __name__ == "__main__":
    unittest.main()
