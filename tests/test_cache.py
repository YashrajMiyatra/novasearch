import unittest
from novasearch import QueryCache


class TestQueryCache(unittest.TestCase):
    def test_lru_eviction_and_ttl_expiry(self):
        cache = QueryCache(max_size=2, ttl_seconds=10.0)
        cache.put(("q1", 5), [{"id": "1"}], now=100.0)
        cache.put(("q2", 5), [{"id": "2"}], now=101.0)

        self.assertEqual(cache.get(("q1", 5), now=102.0), [{"id": "1"}])
        cache.put(("q3", 5), [{"id": "3"}], now=103.0)  # evicts LRU q2
        self.assertIsNone(cache.get(("q2", 5), now=104.0))
        self.assertIsNone(cache.get(("q1", 5), now=115.0))  # expired

        stats = cache.stats()
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 2)
        cache.invalidate()
        self.assertEqual(cache.stats()["size"], 0)

    def test_validation_guards(self):
        with self.assertRaises(ValueError):
            QueryCache(max_size=0)
        with self.assertRaises(ValueError):
            QueryCache(ttl_seconds=0)


if __name__ == "__main__":
    unittest.main()
