import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

from .embeddings import DEFAULT_EMBEDDING_MODEL
from .retriever import SegmentedRetriever
from .vectorstore import open_collection


SEMANTIC_EDGE_TYPES = {
    "related_information",
    "section_links_to_page",
    "section_links_to_anchor",
    "basic_examples_to_anchor",
}

PREFERRED_SECTIONS = [
    "Syntax",
    "Arguments",
    "Usage",
    "Description",
    "Program execution",
    "Basic examples",
    "More examples",
    "Examples",
    "Example",
    "Predefined data",
]


def _item_key(item: dict) -> tuple:
    meta = item.get("metadata") or {}
    return (
        meta.get("language"),
        meta.get("manual"),
        meta.get("file"),
        meta.get("section"),
        meta.get("section_instance", 0),
        meta.get("chunk_id"),
    )


class SegmentedGraphRetriever:
    """Segmented vector retrieval followed by simple 1-hop graph expansion."""

    COLLECTIONS = SegmentedRetriever.COLLECTIONS

    def __init__(
        self,
        db_dir: str,
        graph_dir: str,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        seed_top_k: int = 6,
        graph_max_pages: int = 4,
        graph_chunks_per_page: int = 1,
        final_top_k: int = 10,
        graph_hops: int = 1,
    ):
        self.seed_top_k = seed_top_k
        self.graph_max_pages = graph_max_pages
        self.graph_chunks_per_page = graph_chunks_per_page
        self.final_top_k = final_top_k
        self.graph_hops = graph_hops
        self.seed_retriever = SegmentedRetriever(db_dir, embedding_model)
        self.collections = {
            seg: open_collection(db_dir, name)
            for seg, name in self.COLLECTIONS.items()
        }
        self.edges_by_page = self._load_edges(Path(graph_dir) / "edges.jsonl")

    def _load_edges(self, path: Path) -> dict[tuple[str, str, str], list[dict]]:
        edges_by_page: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                edge = json.loads(line)
                if edge.get("type") not in SEMANTIC_EDGE_TYPES:
                    continue
                target_file = edge.get("target_file")
                if not target_file:
                    continue
                key = (edge.get("language"), edge.get("manual"), edge.get("source_file"))
                edges_by_page[key].append(edge)
        return edges_by_page

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        candidate_k: int = 18,
        language: Optional[str] = "en",
        fallback_language: Optional[str] = "en",
    ) -> list[dict]:
        final_top_k = top_k or self.final_top_k
        seeds = self.seed_retriever.retrieve(
            query,
            top_k=self.seed_top_k,
            candidate_k=candidate_k,
            language=language,
            fallback_language=fallback_language,
        )
        for item in seeds:
            item.setdefault("metadata", {})["retrieval_origin"] = "vector_seed"

        target_edges = self._select_target_edges(seeds)
        expanded = self._fetch_target_chunks(target_edges)

        merged = []
        seen = set()
        for item in seeds + expanded:
            key = _item_key(item)
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)
        return merged[:final_top_k]

    def _select_target_edges(self, seeds: list[dict]) -> list[dict]:
        selected = []
        seen_pages = set()
        frontier = []
        for seed in seeds:
            meta = seed.get("metadata") or {}
            key = (meta.get("language"), meta.get("manual"), meta.get("file"))
            frontier.append(key)

        for hop in range(max(1, self.graph_hops)):
            next_frontier = []
            for key in frontier:
                for edge in self.edges_by_page.get(key, []):
                    target_key = (
                        edge.get("language"),
                        edge.get("manual"),
                        edge.get("target_file"),
                    )
                    if target_key == key or target_key in seen_pages:
                        continue
                    seen_pages.add(target_key)
                    edge = edge.copy()
                    edge["graph_hop"] = hop + 1
                    selected.append(edge)
                    next_frontier.append(target_key)
                    if len(selected) >= self.graph_max_pages:
                        return selected
            frontier = next_frontier
            if not frontier:
                break
        return selected

    def _fetch_target_chunks(self, edges: list[dict]) -> list[dict]:
        chunks = []
        for edge in edges:
            page_chunks = self._get_chunks_for_page(
                language=edge.get("language"),
                manual=edge.get("manual"),
                file=edge.get("target_file"),
            )
            for chunk in page_chunks[: self.graph_chunks_per_page]:
                meta = chunk.setdefault("metadata", {})
                meta["retrieval_origin"] = "graph_1hop"
                meta["graph_relation"] = edge.get("type")
                meta["graph_source_file"] = edge.get("source_file")
                meta["graph_source_section"] = edge.get("source_section")
                meta["graph_link_text"] = edge.get("link_text")
                meta["graph_hop"] = edge.get("graph_hop", 1)
                chunks.append(chunk)
        return chunks

    def _get_chunks_for_page(self, language: str, manual: str, file: str) -> list[dict]:
        results = []
        where = {
            "$and": [
                {"language": language},
                {"manual": manual},
                {"file": file},
            ]
        }
        for seg, collection in self.collections.items():
            try:
                got = collection.get(
                    where=where,
                    include=["documents", "metadatas"],
                    limit=20,
                )
            except Exception:
                continue
            docs = got.get("documents") or []
            metas = got.get("metadatas") or []
            for doc, meta in zip(docs, metas):
                item = {
                    "document": doc,
                    "metadata": meta,
                    "distance": None,
                    "score": None,
                    "segment": seg,
                }
                results.append(item)

        def sort_key(item: dict) -> tuple[int, int]:
            meta = item.get("metadata") or {}
            section = meta.get("section") or ""
            try:
                section_rank = PREFERRED_SECTIONS.index(section)
            except ValueError:
                section_rank = len(PREFERRED_SECTIONS)
            return section_rank, int(meta.get("chunk_id") or 0)

        return sorted(results, key=sort_key)
