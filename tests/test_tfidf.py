import unittest
from novasearch import TFIDFIndex


class TestTFIDFIndex(unittest.TestCase):
    def setUp(self):
        self.index = TFIDFIndex()
        self.index.add_document("d1", "FastAPI async Python web framework", {"topic": "web"})
        self.index.add_document("d2", "Redis in-memory key value database cache", {"topic": "db"})
        self.index.add_document("d3", "Python machine learning tensor autograd engine", {"topic": "ml"})

    def test_cosine_ranking(self):
        results = self.index.search("FastAPI web Python", top_k=3)
        self.assertEqual(results[0]["id"], "d1")
        self.assertGreater(results[0]["score"], results[1]["score"])
        self.assertEqual(results[0]["rank"], 1)

    def test_remove_and_update_document(self):
        self.assertTrue(self.index.remove_document("d2"))
        self.assertFalse(self.index.remove_document("missing"))
        self.assertEqual(self.index.search("Redis cache"), [])

        self.index.add_document("d1", "Completely rewritten storage engine text")
        self.assertEqual(self.index.search("FastAPI"), [])
        self.assertEqual(self.index.search("storage engine")[0]["id"], "d1")

    def test_empty_and_unmatched(self):
        self.assertEqual(self.index.search(""), [])
        self.assertEqual(self.index.search("nonexistentxyz"), [])
        self.assertEqual(self.index.search("Python", top_k=0), [])


if __name__ == "__main__":
    unittest.main()
