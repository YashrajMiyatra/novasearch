import unittest

from novasearch import SlidingWindowChunker, WindowChunk


class TestSlidingWindowChunker(unittest.TestCase):
    def test_overlapping_windows_and_corpus(self):
        chunker = SlidingWindowChunker(window_words=4, overlap_words=2)
        chunks = chunker.chunk("doc1", "w0 w1 w2 w3 w4 w5 w6")
        self.assertEqual(
            chunks,
            [
                WindowChunk("doc1", 0, 0, 4, "w0 w1 w2 w3"),
                WindowChunk("doc1", 1, 2, 6, "w2 w3 w4 w5"),
                WindowChunk("doc1", 2, 4, 7, "w4 w5 w6"),
            ],
        )

        corpus_chunks = chunker.chunk_corpus({"a": "one two", "b": "", "c": "x y z p q"})
        self.assertEqual(len(corpus_chunks), 3)
        self.assertEqual(corpus_chunks[0].doc_id, "a")
        self.assertEqual(corpus_chunks[1].text, "x y z p")

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            SlidingWindowChunker(window_words=0)
        with self.assertRaises(ValueError):
            SlidingWindowChunker(window_words=5, overlap_words=-1)
        with self.assertRaises(ValueError):
            SlidingWindowChunker(window_words=5, overlap_words=5)


if __name__ == "__main__":
    unittest.main()
