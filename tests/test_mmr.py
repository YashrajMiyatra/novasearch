import unittest
from novasearch import maximal_marginal_relevance


class TestMMR(unittest.TestCase):
    def test_lexical_diversity_reranking(self):
        candidates = [
            {"id": "d1", "score": 0.95, "text": "python web framework fastapi async api"},
            {"id": "d2", "score": 0.92, "text": "python web framework fastapi async api guide"},
            {"id": "d3", "score": 0.85, "text": "rust tokio network systems programming"},
        ]
        # With low lambda_mult, diversity is prioritized: d3 beats near-duplicate d2
        reranked = maximal_marginal_relevance(candidates, top_k=2, lambda_mult=0.4)
        self.assertEqual([r["id"] for r in reranked], ["d1", "d3"])
        self.assertEqual(reranked[0]["rank"], 1)
        self.assertEqual(reranked[1]["rank"], 2)

    def test_pure_relevance_mode(self):
        candidates = [
            {"id": "d1", "score": 0.95, "text": "same text tokens"},
            {"id": "d2", "score": 0.92, "text": "same text tokens"},
            {"id": "d3", "score": 0.50, "text": "completely different"},
        ]
        reranked = maximal_marginal_relevance(candidates, top_k=3, lambda_mult=1.0)
        self.assertEqual([r["id"] for r in reranked], ["d1", "d2", "d3"])

    def test_dense_embedding_similarity(self):
        candidates = [
            {"id": "a", "score": 1.0, "text": "a"},
            {"id": "b", "score": 0.9, "text": "b"},
            {"id": "c", "score": 0.8, "text": "c"},
        ]
        embeddings = {
            "a": [1.0, 0.0],
            "b": [0.99, 0.01],  # almost identical direction to a
            "c": [0.0, 1.0],    # orthogonal to a
        }
        reranked = maximal_marginal_relevance(
            candidates, top_k=2, lambda_mult=0.5, embeddings=embeddings
        )
        self.assertEqual([r["id"] for r in reranked], ["a", "c"])

    def test_edge_cases_and_validation(self):
        self.assertEqual(maximal_marginal_relevance([], top_k=5), [])
        self.assertEqual(maximal_marginal_relevance([{"id": "x", "score": 1.0, "text": "x"}], top_k=0), [])
        with self.assertRaises(ValueError):
            maximal_marginal_relevance([{"id": "x", "score": 1.0, "text": "x"}], lambda_mult=1.5)


if __name__ == "__main__":
    unittest.main()
