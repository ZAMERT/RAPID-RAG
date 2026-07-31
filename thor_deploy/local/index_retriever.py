"""
Torch-free hybrid retriever: vector + BM25 + RRF, all from the prebuilt Chroma
index. Query embeddings come from a llama.cpp embedding server (bge-m3 GGUF) via
HTTP — NOT sentence-transformers/torch. Verified identical to the sentence-
transformers embeddings that built the index (cos = 1.0000), so the shipped index
works unchanged.

Only deps: chromadb, rank_bm25, requests (all torch-free).
"""
from typing import List, Optional

import chromadb
import requests

RRF_K = 60
COLLECTIONS = {"s1": "rapid_definitions", "s2": "rapid_syntax", "s3": "rapid_examples"}


def _rrf(rank, weight=1.0):
    return weight / (RRF_K + rank + 1)


def reciprocal_rank_fusion(result_lists, top_k=8):
    scores, items = {}, {}
    for results, weight in result_lists:
        for rank, item in enumerate(results):
            m = item.get("metadata") or {}
            key = "::".join(str(x) for x in (
                m.get("language", ""), m.get("file", ""), m.get("section", ""),
                m.get("section_instance", 0),
                m.get("chunk_id", (item.get("document", "") or "")[:80])))
            scores[key] = scores.get(key, 0.0) + _rrf(rank, weight)
            items.setdefault(key, item)
    ranked = sorted(scores, key=lambda k: scores[k], reverse=True)
    out = []
    for k in ranked[:top_k]:
        it = dict(items[k])
        it["rrf_score"] = scores[k]
        out.append(it)
    return out


class LlamaEmbedder:
    """Encode text with a llama.cpp embedding server (OpenAI /v1/embeddings)."""

    def __init__(self, url="http://127.0.0.1:8081/v1/embeddings"):
        self.url = url
        self.s = requests.Session()
        self.s.trust_env = False   # bypass any localhost proxy

    def encode(self, text: str):
        r = self.s.post(self.url, json={"input": text}, timeout=60)
        r.raise_for_status()
        return r.json()["data"][0]["embedding"]   # L2-normalized (cls pooling)


class _VectorFromIndex:
    """Query the 3 segmented Chroma collections with a llama.cpp query embedding."""

    def __init__(self, db_dir, embedder: "LlamaEmbedder"):
        client = chromadb.PersistentClient(path=db_dir)
        self.embedder = embedder
        self.collections = {}
        for seg, name in COLLECTIONS.items():
            try:
                self.collections[seg] = client.get_collection(name)
            except Exception:
                pass

    def retrieve(self, query, candidate_k=18, language="en"):
        qemb = self.embedder.encode(query)
        cands = []
        for seg, col in self.collections.items():
            kw = dict(query_embeddings=[qemb], n_results=candidate_k,
                      include=["documents", "metadatas", "distances"])
            if language:
                kw["where"] = {"language": language}
            try:
                res = col.query(**kw)
            except Exception:
                continue
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            for d, m, dist in zip(docs, metas, dists):
                cands.append({"document": d, "metadata": m, "distance": dist,
                              "segment": seg})
        best = {}
        for it in cands:
            m = it["metadata"] or {}
            key = (m.get("language"), m.get("file"), m.get("section"),
                   m.get("section_instance", 0), m.get("chunk_id"))
            if key not in best or it["distance"] < best[key]["distance"]:
                best[key] = it
        return sorted(best.values(), key=lambda x: x["distance"])


class _ChromaBM25:
    """BM25 over the chunk text stored in the Chroma index (no source HTML)."""

    def __init__(self, db_dir):
        from rank_bm25 import BM25Okapi
        client = chromadb.PersistentClient(path=db_dir)
        self.docs, self.metas = [], []
        for name in COLLECTIONS.values():
            try:
                got = client.get_collection(name).get(include=["documents", "metadatas"])
            except Exception:
                continue
            for d, m in zip(got.get("documents") or [], got.get("metadatas") or []):
                if d:
                    self.docs.append(d)
                    self.metas.append(m or {})
        if not self.docs:
            raise RuntimeError(f"No documents found in index at {db_dir}")
        print(f"[bm25] built from {len(self.docs)} indexed chunks", flush=True)
        self.bm25 = BM25Okapi([d.lower().split() for d in self.docs])

    def retrieve(self, query, top_k=18, language="en"):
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
    """Vector (llama.cpp embeddings) + Chroma-sourced BM25, fused with RRF. Torch-free."""

    def __init__(self, db_dir, embed_url="http://127.0.0.1:8081/v1/embeddings",
                 vector_weight=1.0, bm25_weight=1.0, embedding_model=None):
        # embedding_model kept for signature compat; ignored (we use llama.cpp)
        self.vector = _VectorFromIndex(db_dir, LlamaEmbedder(embed_url))
        self.bm25 = _ChromaBM25(db_dir)
        self.vw, self.bw = vector_weight, bm25_weight

    def retrieve(self, query, top_k=8, candidate_k=18,
                 language: Optional[str] = "en", fallback_language="en") -> List[dict]:
        vec = self.vector.retrieve(query, candidate_k=candidate_k, language=language)
        kw = self.bm25.retrieve(query, top_k=candidate_k, language=language)
        return reciprocal_rank_fusion([(vec, self.vw), (kw, self.bw)], top_k=top_k)
