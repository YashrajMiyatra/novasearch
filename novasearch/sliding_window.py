"""
Word-level sliding window text chunker for NovaSearch RAG pipelines.
Zero external dependencies required.
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class WindowChunk:
    doc_id: str
    chunk_index: int
    start_word: int
    end_word: int
    text: str


class SlidingWindowChunker:
    """Splits documents into overlapping fixed-size word windows."""

    def __init__(self, window_words: int = 100, overlap_words: int = 20) -> None:
        if window_words < 1:
            raise ValueError(f"window_words must be >= 1, got {window_words}")
        if overlap_words < 0 or overlap_words >= window_words:
            raise ValueError(
                f"overlap_words must be in [0, {window_words}), got {overlap_words}"
            )
        self.window_words = window_words
        self.overlap_words = overlap_words

    def chunk(self, doc_id: str, text: str) -> List[WindowChunk]:
        """Partition text into overlapping WindowChunk records."""
        words = text.split()
        if not words:
            return []
        step = self.window_words - self.overlap_words
        chunks: List[WindowChunk] = []
        idx = 0
        pos = 0
        n = len(words)
        while pos < n:
            end = min(pos + self.window_words, n)
            chunks.append(
                WindowChunk(
                    doc_id=doc_id,
                    chunk_index=idx,
                    start_word=pos,
                    end_word=end,
                    text=" ".join(words[pos:end]),
                )
            )
            if end == n:
                break
            pos += step
            idx += 1
        return chunks

    def chunk_corpus(self, docs: Dict[str, str]) -> List[WindowChunk]:
        """Chunk an entire mapping of {doc_id: text}."""
        out: List[WindowChunk] = []
        for doc_id, text in docs.items():
            out.extend(self.chunk(doc_id, text))
        return out
