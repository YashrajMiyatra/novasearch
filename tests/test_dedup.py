import unittest

from novasearch import SimHashDeduplicator


class TestSimHashDeduplicator(unittest.TestCase):
    def test_exact_and_near_duplicate_detection(self):
        dedup = SimHashDeduplicator(hash_bits=64, max_hamming=12)
        base = (
            "distributed key value store supporting persistence snapshots "
            "replication transactions and fast in memory lookups"
        )
        near = (
            "distributed key value store supporting persistence snapshots "
            "replication transactions and quick in memory lookups"
        )
        unrelated = "neural network autograd tensor backpropagation optimizer scheduler"

        fp1 = dedup.add("doc1", base)
        self.assertEqual(fp1, dedup.fingerprint(base))
        self.assertEqual(dedup.hamming_distance(fp1, fp1), 0)
        self.assertTrue(dedup.is_duplicate(base))
        self.assertIn("doc1", dedup.find_near_duplicates(near))
        self.assertGreater(
            dedup.hamming_distance(fp1, dedup.fingerprint(unrelated)),
            dedup.hamming_distance(fp1, dedup.fingerprint(near)),
        )

    def test_remove_and_empty_text(self):
        dedup = SimHashDeduplicator(hash_bits=64, max_hamming=2)
        self.assertEqual(dedup.fingerprint(""), 0)
        dedup.add("d1", "alpha beta gamma delta")
        self.assertEqual(len(dedup), 1)
        self.assertTrue(dedup.is_duplicate("alpha beta gamma delta"))
        self.assertTrue(dedup.remove("d1"))
        self.assertFalse(dedup.remove("d1"))
        self.assertFalse(dedup.is_duplicate("alpha beta gamma delta"))

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            SimHashDeduplicator(hash_bits=0)
        with self.assertRaises(ValueError):
            SimHashDeduplicator(hash_bits=512)
        with self.assertRaises(ValueError):
            SimHashDeduplicator(hash_bits=32, max_hamming=-1)
        with self.assertRaises(ValueError):
            SimHashDeduplicator(hash_bits=32, max_hamming=33)


if __name__ == "__main__":
    unittest.main()
