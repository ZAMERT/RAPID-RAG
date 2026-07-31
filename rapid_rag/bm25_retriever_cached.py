"""
BM25 Retriever with disk cache.
First run builds index from HTML and saves to .pkl file.
Subsequent runs load from cache (< 1 second vs 5-8 seconds).
"""

import pickle
from pathlib import Path
from typing import List, Optional

from .bm25_retriever import _build_corpus

CACHE_FILE = "bm25_cache.pkl"


class CachedBM25Retriever:
    """Keyword retriever with disk cache — first run builds, subsequent runs load."""

    def __init__(self, manuals: List[dict], cache_dir: str = "."):
        from rank_bm25 import BM25Okapi

        cache_path = Path(cache_dir) / CACHE_FILE

        if cache_path.exists():
            print("Loading BM25 index from cache...")
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            self.bm25 = cached["bm25"]
            self.metadatas = cached["metadatas"]
            self.raw_docs = cached["raw_docs"]
            print(f"BM25 index loaded: {len(self.raw_docs)} documents")
        else:
            print("Building BM25 index from HTML files (first time)...")
            tokenized, self.metadatas, self.raw_docs = _build_corpus(manuals)
            self.bm25 = BM25Okapi(tokenized)
            print(f"BM25 index ready: {len(self.raw_docs)} documents")

            print(f"Saving BM25 cache to {cache_path}...")
            with open(cache_path, "wb") as f:
                pickle.dump({
                    "bm25": self.bm25,
                    "metadatas": self.metadatas,
                    "raw_docs": self.raw_docs,
                }, f)
            print("Cache saved!")

    def retrieve(
        self,
        query: str,
        top_k: int = 12,
        language: Optional[str] = "en",
    ) -> List[dict]:
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )
        results = []
        for i in ranked:
            if scores[i] == 0:
                break
            meta = self.metadatas[i]
            if language and meta.get("language") != language:
                continue
            results.append({
                "document": self.raw_docs[i],
                "metadata": meta,
                "score": float(scores[i]),
                "distance": None,
            })
            if len(results) >= top_k:
                break
        return results