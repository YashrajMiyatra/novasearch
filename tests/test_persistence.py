import json
import os
import tempfile
import unittest
from novasearch import BM25Index, IndexSnapshot, NovaEngine


class TestIndexPersistence(unittest.TestCase):
    def test_bm25_snapshot_roundtrip(self):
        idx = BM25Index(k1=1.2, b=0.8)
        idx.add_document("d1", "hybrid lexical search engine", {"lang": "python"})
        idx.add_document("d2", "dense vector embeddings retrieval", {"lang": "rust"})

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bm25.json")
            count = IndexSnapshot.save_bm25(idx, path)
            self.assertEqual(count, 2)

            restored = IndexSnapshot.load_bm25(path)
            self.assertEqual(restored.k1, 1.2)
            self.assertEqual(restored.b, 0.8)
            self.assertEqual(restored.corpus_size, 2)
            self.assertEqual(
                restored.search("hybrid search", top_k=2),
                idx.search("hybrid search", top_k=2),
            )

    def test_engine_snapshot_roundtrip_and_validation(self):
        engine = NovaEngine()
        engine.index_document("doc1", "fastapi async rest framework", [1.0, 0.0], {"tag": "web"})
        engine.index_document("doc2", "pytorch neural tensor autograd", [0.0, 1.0], {"tag": "ml"})

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "engine.json")
            self.assertEqual(IndexSnapshot.save_engine(engine, path), 2)

            restored = IndexSnapshot.load_engine(path)
            orig_hits = engine.search("fastapi framework", [0.95, 0.05], mode="hybrid", top_k=2)
            rest_hits = restored.search("fastapi framework", [0.95, 0.05], mode="hybrid", top_k=2)
            self.assertEqual([h["id"] for h in rest_hits], [h["id"] for h in orig_hits])
            self.assertEqual(rest_hits[0]["metadata"], {"tag": "web"})

            bad_path = os.path.join(tmpdir, "bad.json")
            with open(bad_path, "w", encoding="utf-8") as fh:
                json.dump({"schema_version": 99}, fh)
            with self.assertRaises(ValueError):
                IndexSnapshot.load_engine(bad_path)


if __name__ == "__main__":
    unittest.main()
