import unittest
from novasearch import BM25Index, NovaEngine


class TestBM25AndEngineMutations(unittest.TestCase):
    def test_bm25_delete_and_update_clean_postings(self):
        idx = BM25Index()
        idx.add_document("d1", "legacy monolith server", {"v": 1})
        idx.add_document("d2", "modern async python", {"v": 1})

        idx.update_document("d1", "distributed vector engine", {"v": 2})
        self.assertNotIn("monolith", idx.inverted_index)
        self.assertEqual(idx.corpus_size, 2)
        hits = idx.search("distributed engine", top_k=2)
        self.assertEqual(hits[0]["id"], "d1")
        self.assertEqual(hits[0]["metadata"], {"v": 2})

        self.assertTrue(idx.delete_document("d1"))
        self.assertFalse(idx.delete_document("missing"))
        self.assertEqual(idx.corpus_size, 1)
        self.assertEqual(idx.search("distributed", top_k=2), [])

    def test_engine_delete_and_update(self):
        engine = NovaEngine()
        engine.index_document("a", "old keyword", [1.0, 0.0])
        engine.index_document("b", "neural network", [0.0, 1.0])

        engine.update_document("a", "quantum search", [0.5, 0.5], {"updated": True})
        self.assertEqual(engine.search("old", mode="bm25", top_k=2), [])

        res = engine.search("quantum", [0.5, 0.5], mode="hybrid", top_k=2)
        self.assertEqual(res[0]["id"], "a")

        self.assertTrue(engine.delete_document("a"))
        self.assertEqual(len(engine.vector_index.vectors), 1)


if __name__ == "__main__":
    unittest.main()
