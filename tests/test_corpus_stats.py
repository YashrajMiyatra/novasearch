import unittest
from novasearch import BM25Index, CorpusStats, NovaEngine


class TestCorpusStats(unittest.TestCase):
    def test_bm25_and_oov_diagnostics(self):
        idx = BM25Index()
        idx.add_document("1", "python search engine")
        idx.add_document("2", "python vector retrieval")

        stats = CorpusStats.inspect_bm25(idx, top_n=2)
        self.assertEqual(stats["corpus_size"], 2)
        self.assertEqual(stats["total_tokens"], 6)
        self.assertEqual(stats["top_terms"][0], ("python", 2))
        self.assertAlmostEqual(CorpusStats.query_oov_rate(idx, "python missingword"), 0.5)
        self.assertAlmostEqual(CorpusStats.query_oov_rate(idx, ""), 0.0)

        with self.assertRaises(ValueError):
            CorpusStats.inspect_bm25(idx, top_n=0)

    def test_engine_diagnostics(self):
        engine = NovaEngine()
        engine.index_document("d1", "hybrid search", [1.0, 0.0, 0.5])
        summary = CorpusStats.inspect_engine(engine, top_n=3)
        self.assertEqual(summary["vector_count"], 1)
        self.assertEqual(summary["vector_dims"], [3])


if __name__ == "__main__":
    unittest.main()
