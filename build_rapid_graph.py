import argparse

from rapid_rag.graph_builder import RapidGraphBuilder, write_graph
from rapid_rag.loaders import DEFAULT_DOC_DIRS, DEFAULT_MANUAL_ROOT


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a standalone document-level graph from extracted ABB RAPID HTML manuals."
    )
    parser.add_argument("--manual-root", type=str, default=DEFAULT_MANUAL_ROOT)
    parser.add_argument("--manual-dir", type=str, default=None)
    parser.add_argument("--languages", nargs="+", default=["en"])
    parser.add_argument("--doc-dirs", nargs="+", default=list(DEFAULT_DOC_DIRS))
    parser.add_argument("--output-dir", type=str, default="rapid_graph")
    return parser.parse_args()


def main():
    args = parse_args()
    builder = RapidGraphBuilder(
        manual_root=args.manual_root,
        languages=args.languages,
        doc_dirs=args.doc_dirs,
        manual_dir=args.manual_dir,
    )
    nodes, edges, summary = builder.build()
    write_graph(nodes, edges, summary, args.output_dir)

    print(f"Graph written to {args.output_dir}")
    print(f"Nodes: {summary['nodes']}")
    print(f"Edges: {summary['edges']}")
    print("Node types:")
    for key, value in summary["node_types"].items():
        print(f"  {key}: {value}")
    print("Edge types:")
    for key, value in summary["edge_types"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
