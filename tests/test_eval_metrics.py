import unittest
from novasearch import compute_precision_at_k, compute_recall_at_k, compute_map


class TestEvalMetrics(unittest.TestCase):
    def test_precision_and_recall_at_k(self):
        retrieved = ["d1", "d2", "d3", "d4"]
        relevant = {"d1", "d3", "d5"}
        self.assertEqual(compute_precision_at_k(retrieved, relevant, k=2), 0.5)
        self.assertEqual(compute_precision_at_k(retrieved, relevant, k=4), 0.5)
        self.assertAlmostEqual(compute_recall_at_k(retrieved, relevant, k=4), 0.6667, places=4)

    def test_map_calculation(self):
        rankings = [
            ["d1", "d2", "d3"],  # hits at rank 1 (1/1) and rank 3 (2/3) -> AP = (1 + 2/3)/2 = 0.8333
            ["x", "d4"],         # hit at rank 2 (1/2) -> AP = 0.5
        ]
        ground_truth = [{"d1", "d3"}, {"d4"}]
        self.assertAlmostEqual(compute_map(rankings, ground_truth), 0.6667, places=4)

    def test_edge_cases(self):
        self.assertEqual(compute_precision_at_k([], {"d1"}, k=5), 0.0)
        self.assertEqual(compute_recall_at_k(["d1"], set(), k=5), 0.0)
        self.assertEqual(compute_map([], []), 0.0)


if __name__ == "__main__":
    unittest.main()
