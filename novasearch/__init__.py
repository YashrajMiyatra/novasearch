"""
NovaSearch: Hybrid Search Engine combining BM25 Lexical Matching, Vector Search, and Reciprocal Rank Fusion.
"""

__version__ = "1.0.0"

from .engine import NovaEngine
from .bm25 import BM25Index, BM25PlusIndex, BM25LIndex, BM25FIndex
from .vector_index import VectorIndex
from .fusion import reciprocal_rank_fusion, maximal_marginal_relevance, HybridRetriever
from .crawler import FileCrawler
from .highlighter import highlight_snippets
from .tokenizer import tokenize, NgramTokenizer, StopwordFilter
from .metrics import (
    compute_mrr,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_map,
)
from .chunker import RecursiveTextSplitter, TextChunk
from .query_expansion import QueryExpander
from .filter import MetadataFilter
from .fuzzy import FuzzyMatcher, levenshtein_distance
from .jaccard import jaccard_similarity, token_jaccard, shingle_jaccard
from .vectorizer import CharNgramVectorizer
from .trie import TrieSuggester
from .spellcheck import SpellChecker
from .rewriter import QueryRewriter
from .synonyms import SynonymFilter
from .phonetic import SoundexFilter
from .stemmer import PorterStemmer
from .automaton import LevenshteinAutomaton
from .tfidf import TFIDFIndex
from .phrase import PhraseIndex
from .facets import FacetAggregator
from .persistence import IndexSnapshot
from .corpus_stats import CorpusStats
from .cache import QueryCache
from .dedup import SimHashDeduplicator
from .minhash import MinHashDeduplicator
from .sliding_window import SlidingWindowChunker, WindowChunk

__all__ = [
    "NovaEngine",
    "BM25Index",
    "BM25PlusIndex",
    "BM25LIndex",
    "BM25FIndex",
    "VectorIndex",
    "reciprocal_rank_fusion",
    "maximal_marginal_relevance",
    "HybridRetriever",
    "FileCrawler",
    "highlight_snippets",
    "tokenize",
    "NgramTokenizer",
    "StopwordFilter",
    "compute_mrr",
    "compute_ndcg_at_k",
    "compute_precision_at_k",
    "compute_recall_at_k",
    "compute_map",
    "RecursiveTextSplitter",
    "TextChunk",
    "QueryExpander",
    "MetadataFilter",
    "FuzzyMatcher",
    "levenshtein_distance",
    "jaccard_similarity",
    "token_jaccard",
    "shingle_jaccard",
    "CharNgramVectorizer",
    "TrieSuggester",
    "SpellChecker",
    "QueryRewriter",
    "SynonymFilter",
    "SoundexFilter",
    "PorterStemmer",
    "LevenshteinAutomaton",
    "TFIDFIndex",
    "PhraseIndex",
    "FacetAggregator",
    "IndexSnapshot",
    "CorpusStats",
    "QueryCache",
    "SimHashDeduplicator",
    "MinHashDeduplicator",
    "SlidingWindowChunker",
    "WindowChunk",
]
