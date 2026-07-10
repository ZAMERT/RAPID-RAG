"""
Index-only hybrid retriever: runs the same vector + BM25 + RRF retrieval as
rapid_rag.HybridRetriever, but sources BM25 from the chunk TEXT already stored in
the Chroma index instead of re-reading the source HTML manuals. This lets the
pipeline run from a prebuilt index alone (e.g. a shipped rapid_chroma_db_segmented),
with no manuals on disk.

Query encoding uses the same embedding model the index was built with (bge-m3 by
default). Output shape matches HybridRetriever.retrieve (items carry
'document', 'metadata', 'rrf_score').
"""
from typing import List, Optional

import chromadb

from rapid_rag.embeddings import DEFAULT_EMBEDDING_MODEL
from rapid_rag.hybrid_retriever import reciprocal_rank_fusion
from rapid_rag.retriever import SegmentedRetriever


class _ChromaBM25:
    """BM25 over every chunk already stored in the Chroma DB (no HTML needed)."""

    def __init__(self, db_dir: str):
        from rank_bm25 import BM25Okapi

        client = chromadb.PersistentClient(db_dir)
        self.docs: list[str] = []
        self.metas: list[dict] = []
        for col in client.list_collections():
            got = col.get(include=["documents", "metadatas"])
            docs = got.get("documents") or []
            metas = got.get("metadatas") or []
            for d, m in zip(docs, metas):
                if d:
                    self.docs.append(d)
                    self.metas.append(m or {})
        if not self.docs:
            raise RuntimeError(f"No documents found in Chroma index at {db_dir}")
        print(f"[bm25] built from {len(self.docs)} indexed chunks", flush=True)
        self.bm25 = BM25Okapi([d.lower().split() for d in self.docs])

    def retrieve(self, query: str, top_k: int = 12,
                 language: Optional[str] = "en") -> List[dict]:
        scores = self.bm25.get_scores(query.lower().split())
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order:
            if scores[i] == 0:
                break
            m = self.metas[i]
            if language and m.get("language") != language:
                continue
            out.append({"document": self.docs[i], "metadata": m,
                        "score": float(scores[i]), "distance": None})
            if len(out) >= top_k:
                break
        return out


class HybridFromIndex:
    """Vector (SegmentedRetriever) + Chroma-sourced BM25, fused with RRF."""

    def __init__(self, db_dir: str, embedding_model: str = DEFAULT_EMBEDDING_MODEL,
                 vector_weight: float = 1.0, bm25_weight: float = 1.0):
        self.vector = SegmentedRetriever(db_dir, embedding_model)
        self.bm25 = _ChromaBM25(db_dir)
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

    def retrieve(self, query: str, top_k: int = 8, candidate_k: int = 18,
                 language: Optional[str] = "en",
                 fallback_language: Optional[str] = "en") -> List[dict]:
        vec = self.vector.retrieve(query, top_k=candidate_k, candidate_k=candidate_k,
                                   language=language, fallback_language=fallback_language)
        kw = self.bm25.retrieve(query, top_k=candidate_k, language=language)
        return reciprocal_rank_fusion(
            [(vec, self.vector_weight), (kw, self.bm25_weight)], top_k=top_k)
