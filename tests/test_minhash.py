import unittest

from novasearch import MinHashDeduplicator


class TestMinHashDeduplicator(unittest.TestCase):
    def test_similarity_and_near_duplicate_detection(self):
        dedup = MinHashDeduplicator(num_perm=64, shingle_size=3, threshold=0.6)
        base = "distributed in memory key value store with persistence snapshots"
        near = "distributed in memory key value store with persistence backups"
        unrelated = "quantum mechanics eigenvalues wavefunctions harmonic oscillator"

        sig_base = dedup.add("doc1", base)
        self.assertEqual(len(sig_base), 64)
        self.assertEqual(dedup.estimate_similarity(sig_base, sig_base), 1.0)
        self.assertTrue(dedup.is_duplicate(base))

        sim_near = dedup.estimate_similarity(sig_base, dedup.signature(near))
        sim_unrel = dedup.estimate_similarity(sig_base, dedup.signature(unrelated))
        self.assertGreater(sim_near, sim_unrel)
        self.assertIn("doc1", dedup.find_similar(near))
        self.assertNotIn("doc1", dedup.find_similar(unrelated))

    def test_remove_empty_and_validation(self):
        dedup = MinHashDeduplicator(num_perm=32, shingle_size=3, threshold=0.5)
        self.assertEqual(dedup.signature(""), [])
        self.assertFalse(dedup.is_duplicate(""))
        dedup.add("d1", "alpha beta gamma")
        self.assertEqual(len(dedup), 1)
        self.assertTrue(dedup.remove("d1"))
        self.assertFalse(dedup.remove("d1"))

        with self.assertRaises(ValueError):
            MinHashDeduplicator(num_perm=0)
        with self.assertRaises(ValueError):
            MinHashDeduplicator(shingle_size=0)
        with self.assertRaises(ValueError):
            MinHashDeduplicator(threshold=1.5)
        with self.assertRaises(ValueError):
            MinHashDeduplicator.estimate_similarity([1, 2], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
