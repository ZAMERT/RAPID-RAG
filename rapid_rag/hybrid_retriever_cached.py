"""
HybridRetriever with cached BM25 index.
Same as hybrid_retriever.py but uses CachedBM25Retriever for faster startup.
"""

from typing import List, Optional

from .bm25_retriever_cached import CachedBM25Retriever
from .embeddings import DEFAULT_EMBEDDING_MODEL
from .retriever import SegmentedRetriever
from .hybrid_retriever import reciprocal_rank_fusion


class CachedHybridRetriever:
    """Combines SegmentedRetriever (vector) + CachedBM25Retriever (keyword) via RRF."""

    def __init__(
        self,
        db_dir: str,
        manuals: list[dict],
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ):
        self.vector = SegmentedRetriever(db_dir, embedding_model)
        self.bm25 = CachedBM25Retriever(manuals)
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        candidate_k: int = 12,
        language: Optional[str] = "en",
        fallback_language: Optional[str] = "en",
    ) -> List[dict]:
        vector_results = self.vector.retrieve(
            query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            language=language,
            fallback_language=fallback_language,
        )
        bm25_results = self.bm25.retrieve(query, top_k=candidate_k, language=language)
        return reciprocal_rank_fusion(
            [
                (vector_results, self.vector_weight),
                (bm25_results, self.bm25_weight),
            ],
            top_k=top_k,
        )