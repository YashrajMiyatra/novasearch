import unittest
from novasearch import BM25FIndex, BM25Index, BM25PlusIndex, NovaEngine


class TestBatchSearch(unittest.TestCase):
    def test_bm25_and_bm25f_search_batch(self):
        idx = BM25Index()
        idx.add_document("1", "python async http client")
        idx.add_document("2", "rust terminal ui profiler")
        res = idx.search_batch(["python", "rust"], top_k=1)
        self.assertEqual(res["python"][0]["id"], "1")
        self.assertEqual(res["rust"][0]["id"], "2")

        plus = BM25PlusIndex()
        plus.add_document("1", "vector similarity")
        self.assertEqual(plus.search_batch(["vector"])["vector"][0]["id"], "1")

        fidx = BM25FIndex()
        fidx.add_document("a", {"title": "search engine", "body": "bm25f scoring"})
        self.assertEqual(fidx.search_batch(["search"])["search"][0]["id"], "a")

    def test_engine_search_batch_and_validation(self):
        engine = NovaEngine()
        engine.index_document("d1", "redis key value store", [1.0, 0.0])
        engine.index_document("d2", "neural autograd engine", [0.0, 1.0])

        out = engine.search_batch(
            ["redis", "autograd"],
            query_vectors=[[1.0, 0.0], [0.0, 1.0]],
            mode="hybrid",
            top_k=1,
        )
        self.assertEqual(out[0][0]["id"], "d1")
        self.assertEqual(out[1][0]["id"], "d2")

        with self.assertRaises(ValueError):
            engine.search_batch(["only_one"], query_vectors=[[1.0, 0.0], [0.0, 1.0]])


if __name__ == "__main__":
    unittest.main()
