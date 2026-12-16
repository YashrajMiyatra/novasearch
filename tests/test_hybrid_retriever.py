import unittest
from novasearch import HybridRetriever


class TestHybridRetriever(unittest.TestCase):
    def setUp(self):
        self.retriever = HybridRetriever(rrf_k=60)
        self.retriever.add_document(
            "d1",
            "python asyncio web server framework",
            vector=[1.0, 0.0, 0.0],
            metadata={"topic": "web"},
        )
        self.retriever.add_document(
            "d2",
            "python asyncio event loop coroutines",
            vector=[0.98, 0.2, 0.0],
            metadata={"topic": "async"},
        )
        self.retriever.add_document(
            "d3",
            "distributed vector database search engine",
            vector=[0.0, 1.0, 0.0],
            metadata={"topic": "search"},
        )
        self.retriever.add_document(
            "d4",
            "container namespace isolation linux kernel",
            vector=[0.0, 0.0, 1.0],
            metadata={"topic": "systems"},
        )

    def test_hybrid_rrf_combines_sparse_and_dense(self):
        results = self.retriever.search(
            query_text="python asyncio",
            query_vector=[1.0, 0.1, 0.0],
            top_k=3,
        )
        self.assertGreaterEqual(len(results), 2)
        ids = [r["id"] for r in results]
        self.assertIn("d1", ids[:2])
        self.assertIn("d2", ids[:2])
        self.assertIn("text", results[0])
        self.assertIn("metadata", results[0])
        self.assertIn("rrf_score", results[0])

    def test_sparse_only_and_dense_only_modes(self):
        sparse_only = self.retriever.search(query_text="kernel namespace", top_k=2)
        self.assertEqual(sparse_only[0]["id"], "d4")

        dense_only = self.retriever.search(query_vector=[0.0, 1.0, 0.0], top_k=2)
        self.assertEqual(dense_only[0]["id"], "d3")

    def test_hybrid_with_mmr_diversity(self):
        results = self.retriever.search(
            query_text="python asyncio",
            query_vector=[0.8, 0.6, 0.0],
            top_k=3,
            candidate_k=4,
            use_mmr=True,
            lambda_mult=0.5,
        )
        self.assertEqual(len(results), 3)
        self.assertIn("mmr_score", results[0])
        self.assertEqual([r["rank"] for r in results], [1, 2, 3])

    def test_edge_cases_and_validation(self):
        self.assertEqual(self.retriever.search(), [])
        self.assertEqual(self.retriever.search(query_text="python", top_k=0), [])
        with self.assertRaises(ValueError):
            HybridRetriever(rrf_k=0)


if __name__ == "__main__":
    unittest.main()
