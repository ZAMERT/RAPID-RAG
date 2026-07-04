import json
import re
import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import urldefrag, unquote

from bs4 import BeautifulSoup, Tag

from .loaders import discover_manual_dirs, html_files
from .parser import clean_inline_text, node_text, page_title, parse_toc


@dataclass(frozen=True)
class GraphNode:
    id: str
    type: str
    label: str
    language: str
    manual: str
    file: Optional[str] = None
    section: Optional[str] = None
    anchor: Optional[str] = None


@dataclass(frozen=True)
class GraphEdge:
    id: str
    type: str
    source: str
    target: str
    language: str
    manual: str
    source_file: str
    source_section: Optional[str] = None
    target_file: Optional[str] = None
    target_anchor: Optional[str] = None
    link_text: Optional[str] = None
    href: Optional[str] = None
    context: Optional[str] = None


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return slug[:80] or "node"


def _page_id(language: str, manual: str, rel_file: str) -> str:
    return f"page:{language}/{manual}/{rel_file}"


def _section_id(language: str, manual: str, rel_file: str, index: int, section: str) -> str:
    return f"section:{language}/{manual}/{rel_file}#{index}:{_slug(section)}"


def _anchor_id(language: str, manual: str, rel_file: str, anchor: str) -> str:
    return f"anchor:{language}/{manual}/{rel_file}#{anchor}"


def _edge_id(edge_type: str, source: str, target: str, href: Optional[str] = None, index: int = 0) -> str:
    raw = "::".join([edge_type, source, target, href or "", str(index)])
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return f"edge:{edge_type}:{_slug(source)}:{digest}"


def _read_soup(path: Path) -> BeautifulSoup:
    return BeautifulSoup(path.read_text(errors="ignore"), "lxml")


def _iter_section_rows(soup: BeautifulSoup) -> Iterable[tuple[int, str, Tag]]:
    seen = set()
    index = 0
    for label in soup.select("span.blocklabel"):
        label_cell = label.find_parent("td")
        if not label_cell:
            continue
        row = label_cell.find_parent("tr")
        if not row:
            continue
        cells = row.find_all("td", recursive=False)
        if len(cells) < 2:
            continue
        section = node_text(label)
        if not section:
            continue
        key = (section, clean_inline_text(cells[1].get_text(" ", strip=True)))
        if key in seen:
            continue
        seen.add(key)
        yield index, section, cells[1]
        index += 1


def _anchor_names(node: Tag) -> List[str]:
    anchors = []
    for tag in node.find_all(True):
        for attr in ("id", "name"):
            value = tag.get(attr)
            if value:
                anchors.append(str(value))
    return anchors


def _normalize_href(href: str, source_file: Path) -> tuple[Optional[str], Optional[str]]:
    href = href.strip()
    if not href or href.startswith(("http://", "https://", "mailto:", "javascript:")):
        return None, None
    path_part, anchor = urldefrag(href)
    if not path_part:
        return source_file.as_posix(), anchor or None
    path_part = unquote(path_part).replace("\\", "/")
    normalized = (source_file.parent / path_part).as_posix()
    return normalized, anchor or None


def _edge_type(section: str, target_file: Optional[str], source_file: str, target_anchor: Optional[str]) -> str:
    normalized = section.strip().lower()
    if normalized == "related information":
        return "related_information"
    if normalized == "basic examples" and target_file == source_file and target_anchor:
        return "basic_examples_to_anchor"
    if target_anchor:
        return "section_links_to_anchor"
    return "section_links_to_page"


class RapidGraphBuilder:
    def __init__(
        self,
        manual_root: str,
        languages: List[str],
        doc_dirs: List[str],
        manual_dir: Optional[str] = None,
    ):
        self.manuals = discover_manual_dirs(
            manual_root=manual_root,
            languages=languages,
            doc_dirs=doc_dirs,
            manual_dir=manual_dir,
        )
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: Dict[str, GraphEdge] = {}
        self.page_titles: Dict[tuple[str, str, str], str] = {}
        self.page_files: set[tuple[str, str, str]] = set()

    def build(self) -> tuple[List[GraphNode], List[GraphEdge], dict]:
        for manual in self.manuals:
            self._index_pages(manual)
        for manual in self.manuals:
            self._extract_sections_and_links(manual)
        return list(self.nodes.values()), list(self.edges.values()), self._summary()

    def _add_node(self, node: GraphNode) -> None:
        self.nodes.setdefault(node.id, node)

    def _add_edge(self, edge: GraphEdge) -> None:
        self.edges.setdefault(edge.id, edge)

    def _index_pages(self, manual: dict) -> None:
        language = manual["language"]
        manual_name = manual["manual_name"]
        manual_dir = Path(manual["manual_dir"])
        toc_titles = parse_toc(manual_dir / "toc.hhc")

        for html_file in html_files(manual_dir):
            rel_file = html_file.relative_to(manual_dir).as_posix()
            soup = _read_soup(html_file)
            title = toc_titles.get(html_file.name) or page_title(soup, html_file.stem)
            page_id = _page_id(language, manual_name, rel_file)
            self.page_titles[(language, manual_name, rel_file)] = title
            self.page_files.add((language, manual_name, rel_file))
            self._add_node(
                GraphNode(
                    id=page_id,
                    type="page",
                    label=title,
                    language=language,
                    manual=manual_name,
                    file=rel_file,
                )
            )

    def _extract_sections_and_links(self, manual: dict) -> None:
        language = manual["language"]
        manual_name = manual["manual_name"]
        manual_dir = Path(manual["manual_dir"])

        for html_file in html_files(manual_dir):
            rel_file = html_file.relative_to(manual_dir).as_posix()
            page_id = _page_id(language, manual_name, rel_file)
            soup = _read_soup(html_file)

            for anchor in _anchor_names(soup):
                anchor_id = _anchor_id(language, manual_name, rel_file, anchor)
                self._add_node(
                    GraphNode(
                        id=anchor_id,
                        type="anchor",
                        label=anchor,
                        language=language,
                        manual=manual_name,
                        file=rel_file,
                        anchor=anchor,
                    )
                )
                self._add_edge(
                    GraphEdge(
                        id=_edge_id("page_has_anchor", page_id, anchor_id),
                        type="page_has_anchor",
                        source=page_id,
                        target=anchor_id,
                        language=language,
                        manual=manual_name,
                        source_file=rel_file,
                        target_file=rel_file,
                        target_anchor=anchor,
                    )
                )

            for section_index, section, body_cell in _iter_section_rows(soup):
                section_id = _section_id(language, manual_name, rel_file, section_index, section)
                self._add_node(
                    GraphNode(
                        id=section_id,
                        type="section",
                        label=section,
                        language=language,
                        manual=manual_name,
                        file=rel_file,
                        section=section,
                    )
                )
                self._add_edge(
                    GraphEdge(
                        id=_edge_id("page_has_section", page_id, section_id),
                        type="page_has_section",
                        source=page_id,
                        target=section_id,
                        language=language,
                        manual=manual_name,
                        source_file=rel_file,
                        source_section=section,
                        target_file=rel_file,
                    )
                )
                self._extract_links_from_section(
                    language=language,
                    manual=manual_name,
                    source_file=rel_file,
                    source_section=section,
                    section_id=section_id,
                    body_cell=body_cell,
                )

    def _extract_links_from_section(
        self,
        language: str,
        manual: str,
        source_file: str,
        source_section: str,
        section_id: str,
        body_cell: Tag,
    ) -> None:
        for index, link in enumerate(body_cell.find_all("a", href=True)):
            href = link.get("href", "")
            target_file, target_anchor = _normalize_href(href, Path(source_file))
            if not target_file:
                continue

            target_key = (language, manual, target_file)
            link_text = clean_inline_text(link.get_text(" ", strip=True))
            context = clean_inline_text(link.find_parent(["p", "td", "li"]).get_text(" ", strip=True)) if link.find_parent(["p", "td", "li"]) else None

            if target_key in self.page_files:
                target_id = _page_id(language, manual, target_file)
                target_title = self.page_titles.get(target_key, target_file)
            else:
                target_id = f"external_page:{language}/{manual}/{target_file}"
                target_title = target_file
                self._add_node(
                    GraphNode(
                        id=target_id,
                        type="external_page",
                        label=target_title,
                        language=language,
                        manual=manual,
                        file=target_file,
                    )
                )

            if target_anchor:
                anchor_id = _anchor_id(language, manual, target_file, target_anchor)
                self._add_node(
                    GraphNode(
                        id=anchor_id,
                        type="anchor",
                        label=target_anchor,
                        language=language,
                        manual=manual,
                        file=target_file,
                        anchor=target_anchor,
                    )
                )
                target_id = anchor_id

            edge_type = _edge_type(source_section, target_file, source_file, target_anchor)
            self._add_edge(
                GraphEdge(
                    id=_edge_id(edge_type, section_id, target_id, href, index),
                    type=edge_type,
                    source=section_id,
                    target=target_id,
                    language=language,
                    manual=manual,
                    source_file=source_file,
                    source_section=source_section,
                    target_file=target_file,
                    target_anchor=target_anchor,
                    link_text=link_text or target_title,
                    href=href,
                    context=context,
                )
            )

    def _summary(self) -> dict:
        node_counts = Counter(node.type for node in self.nodes.values())
        edge_counts = Counter(edge.type for edge in self.edges.values())
        section_link_counts = Counter(
            edge.source_section
            for edge in self.edges.values()
            if edge.href and edge.source_section
        )
        manuals = [
            {
                "language": manual["language"],
                "manual_name": manual["manual_name"],
                "manual_dir": str(manual["manual_dir"]),
            }
            for manual in self.manuals
        ]
        return {
            "manuals": manuals,
            "nodes": sum(node_counts.values()),
            "edges": sum(edge_counts.values()),
            "node_types": dict(sorted(node_counts.items())),
            "edge_types": dict(sorted(edge_counts.items())),
            "top_linking_sections": dict(section_link_counts.most_common(20)),
        }


def write_graph(nodes: List[GraphNode], edges: List[GraphEdge], summary: dict, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "nodes.jsonl", (asdict(node) for node in nodes))
    _write_jsonl(out / "edges.jsonl", (asdict(edge) for edge in edges))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
