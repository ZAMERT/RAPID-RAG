# RAPID RAG — ABB Robot Code Generation with Retrieval-Augmented Generation

## Overview
RAG pipeline that retrieves relevant ABB RAPID manual sections and generates
valid RAPID code via an LLM. Two retrieval modes are supported: a baseline
single-collection vector search, and an improved hybrid search over three
semantically segmented collections.

---

## Pipeline

### Step 1 — Extract Documentation

The source manual is packed as a `.rspak` file (ZIP format). Unzip it, then
extract the CHM help files into HTML using `7z`.

```bash
unzip ABB.RobotWareDoc.OmniCore-7.10.rspak -d rapid_docs

7z x rapid_docs/ABB.RobotWareDoc.OmniCore-7.10/Documentation/en/3HAC065038_TRM_RAPID_RW_7-en.chm \
    -orapid_docs/ABB.RobotWareDoc.OmniCore-7.10/Documentation/en/rapid_manual_html
```

This produces 669 HTML files, one per RAPID instruction or data type. The
extracted RobotWare documentation also includes `rapid_kernel` and
`rapid_overview`, which are indexed by default in the segmented pipeline.

---

### Step 2 — Build the Index

There are three build artifacts used by the current experiments:

| Artifact | Build script | Default output | Used by |
|---|---|---|---|
| Baseline vector DB | `build_all_manuals_baseline.sh` | `rapid_chroma_db_all_en/` | single-collection baseline RAG |
| Segmented vector DB | `build_all_manuals_segmented.sh` | `rapid_chroma_db_segmented_all_en/` | segmented RAG / closed-loop segmented RAG |
| Document graph | `build_all_manuals_graph.sh` | `rapid_graph_all_en/` | graph-augmented segmented retrieval |

For the full English RobotWare manual set, run the helper scripts from the
project root:

```bash
./build_all_manuals_baseline.sh
./build_all_manuals_segmented.sh
./build_all_manuals_graph.sh
```

Each helper script extracts the required CHM files if needed. The baseline and
segmented scripts build ChromaDB directories. The graph script builds standalone
JSONL graph files (`nodes.jsonl`, `edges.jsonl`, `summary.json`) and does not
create embeddings.

The lower-level commands below show the underlying indexing modes.

#### Chunking Logic

Each HTML file is parsed using BeautifulSoup. The ABB manual uses a consistent
`<span class="blocklabel">` structure to divide each instruction page into named
sections (e.g. `Usage`, `Arguments`, `Basic examples`, `Syntax`). The parser
extracts each section as an independent text block. Inline tags are joined with
spaces so normal prose is not fragmented, while ABB RAPID code blocks inside
`div.computerscripts` are preserved line by line.

Long sections are then split into overlapping chunks:
- Maximum **1800 characters** per chunk
- **250 character overlap** between adjacent chunks
- Split boundaries follow natural breaks: newline → period → semicolon (in priority order)
- RAPID code blocks are detected and chunk boundaries are moved to avoid
  splitting code in the middle when practical
- Chunks shorter than 50 characters are discarded

Each chunk is stored with metadata: instruction title, section name, source file,
language, source manual directory, and document version.

#### Option A — Original (single collection)

All sections from all instruction pages are indexed into one flat collection,
regardless of section type.

```bash
python3 build_rapid_index.py \
    --manual-root rapid_docs/ABB.RobotWareDoc.OmniCore-7.10/Documentation \
    --languages en
```

Output: `rapid_chroma_db/` — collection `rapid_manual`

For the all-manual helper script, the corresponding output is
`rapid_chroma_db_all_en/`.

#### Option B — Segmented (three collections, recommended)

Before indexing, each section is classified by its `blocklabel` type and routed
to a dedicated collection. This includes API reference pages, RAPID language
kernel pages, and RAPID overview/programming principle pages.

```bash
python3 build_rapid_index_segmented.py \
    --manual-root rapid_docs/ABB.RobotWareDoc.OmniCore-7.10/Documentation \
    --languages en
```

Output: `rapid_chroma_db_segmented/` — three collections:

For the all-manual helper script, the corresponding output is
`rapid_chroma_db_segmented_all_en/`.

| Collection | Blocklabel sections indexed |
|---|---|
| `rapid_definitions` | Usage, Arguments, Program execution, Error handling, Return value, Description, Definition, Introduction, Programming principles, Parameters, Instructions, Data, General, Limitations |
| `rapid_syntax` | Syntax, Syntax rules, Predefined data |
| `rapid_examples` | Basic examples, Basic example, More examples, Examples, Example |

Sections such as `Related information`, `References`, and `About this manual`
are skipped entirely as they contain little actionable code generation content.

Default manual directories:

- `rapid_manual_html` — RAPID instruction/function/data type reference
- `rapid_kernel` — RAPID language core semantics
- `rapid_overview` — programming principles, motion concepts, coordinate systems, and execution model

---

### Step 3 — Generate RAPID Code

#### Original pipeline (single collection, vector only)

```bash
python3 generate_rapid.py "move to pick position and close gripper"
```

#### Hybrid pipeline (segmented vector + BM25 keyword, merged via RRF)

```bash
python3 generate_rapid_hybrid.py "move to pick position and close gripper"
```

Enable optional CrossEncoder reranking after hybrid retrieval:

```bash
python3 generate_rapid_hybrid.py "move to pick position and close gripper" --rerank
```

#### Closed-loop pipeline with segmented RAG

The closed-loop generator uses the segmented DB through the hybrid retriever
(segmented vector retrieval + BM25 + optional rerank). In normal use, switching
to the all-manual segmented database is just a `--db-dir` parameter change:

```bash
python3 generate_rapid_hybrid_closed_loop.py \
    --db-dir rapid_chroma_db_segmented_all_en \
    "wait for diStart, move to pPick, set doGrip, move to pPlace, reset doGrip"
```

There are two closed-loop entry points:

| File | Purpose |
|---|---|
| `generate_rapid_hybrid_closed_loop.py` | Single-task generation entry point. It retrieves context, calls the LLM, validates the RAPID code, and repairs it if needed. |
| `run_closed_loop_queries.sh` | Batch/demo wrapper. It calls `generate_rapid_hybrid_closed_loop.py` repeatedly for a fixed set of queries and writes outputs to a `closed_loop_outputs*` directory. |

Use `generate_rapid_hybrid_closed_loop.py` for normal one-off generation. Use
`run_closed_loop_queries.sh` only when you want to run the predefined batch
examples.

Useful closed-loop arguments:

```
--db-dir          segmented Chroma DB path
--manual-root     extracted ABB documentation root
--doc-dirs        manual directories used for BM25 context
--top-k           final chunks sent to the LLM (default: 8)
--candidate-k     retrieval candidates before rerank/merge (default: 18)
--vector-weight   vector retrieval weight in RRF
--bm25-weight     BM25 retrieval weight in RRF
--rerank          enable CrossEncoder reranking
--max-loop        maximum validation/repair loops (default: 2)
--show-trace      print closed-loop validation and repair trace
```

For the combined English manual set, use the all-manual doc directories:

```bash
python3 generate_rapid_hybrid_closed_loop.py \
    --db-dir rapid_chroma_db_segmented_all_en \
    --doc-dirs rapid_manual_html rapid_kernel rapid_overview system_parameters \
      controller_software profinet_controller_device functional_safety_safemove io_engineering \
    --show-trace \
    "generate RAPID code that waits for diStart, moves to pWork, and sets doDone"
```

#### Graph-augmented segmented retrieval

The graph layer is separate from the prompt. It changes the retrieved chunk set
before the prompt is built:

1. Run segmented vector retrieval to get seed chunks.
2. Read each seed chunk's `(language, manual, file)` metadata.
3. Follow document graph edges from that page, such as `related_information`,
   `section_links_to_page`, `section_links_to_anchor`, and
   `basic_examples_to_anchor`.
4. Fetch preferred chunks from the linked target pages.
5. Merge seed chunks and graph-expanded chunks, then send the final chunk list
   to the same prompt builder.

Build the graph:

```bash
python3 build_rapid_graph.py \
    --manual-root rapid_docs/ABB.RobotWareDoc.OmniCore-7.10/Documentation \
    --languages en \
    --doc-dirs rapid_manual_html rapid_kernel rapid_overview system_parameters \
      controller_software profinet_controller_device functional_safety_safemove io_engineering \
    --output-dir rapid_graph_all_en
```

Or use the helper script for the eight English manuals:

```bash
./build_all_manuals_graph.sh
```

Use graph-expanded retrieval in the closed-loop CLI by adding `--graph-dir`.
This switches retrieval from hybrid segmented/BM25 to segmented vector seeds
plus graph-expanded chunks:

```bash
python3 generate_rapid_hybrid_closed_loop.py \
    --db-dir rapid_chroma_db_segmented_all_en \
    --graph-dir rapid_graph_all_en \
    --graph-hops 1 \
    --graph-max-pages 4 \
    --graph-chunks-per-page 1 \
    --top-k 10 \
    "fix this RAPID code: MoveJ p1, 200, z50, tool0;"
```

The same graph retriever can also be used directly from Python:

```python
from rapid_rag.graph_retriever import SegmentedGraphRetriever

retriever = SegmentedGraphRetriever(
    db_dir="rapid_chroma_db_segmented_all_en",
    graph_dir="rapid_graph_all_en",
    seed_top_k=6,
    graph_max_pages=4,
    graph_chunks_per_page=1,
    final_top_k=10,
    graph_hops=1,  # use 2 for two-hop expansion
)

chunks = retriever.retrieve(
    "fix this RAPID code: MoveJ p1, 200, z50, tool0;",
    top_k=10,
    candidate_k=18,
    language="en",
    fallback_language="en",
)
```

Current graph retrieval knobs:

```
seed_top_k             vector seed chunks before graph expansion
graph_max_pages        maximum linked pages to add
graph_chunks_per_page  chunks fetched from each linked page
final_top_k            final merged chunks returned to the prompt
graph_hops             1-hop or 2-hop graph expansion
```

In CLI use, `--graph-dir` enables graph retrieval and `--graph-hops`,
`--graph-max-pages`, `--graph-chunks-per-page`, and `--top-k` control the graph
expansion size.

Optional arguments:

```
--vector-weight   weight of vector retrieval in RRF merge (default: 1.0)
--bm25-weight     weight of BM25 retrieval in RRF merge (default: 1.0)
--top-k           number of chunks sent to LLM (default: 8)
--candidate-k     candidates retrieved per retriever before merging (default: 18)
--language        preferred manual language (default: en)
--rerank          enable CrossEncoder reranking after hybrid retrieval
--rerank-model    CrossEncoder model used with --rerank
```

---

## Architecture

```
User query
    │
    ├─► SegmentedRetriever (vector search across 3 collections)
    │       bge-m3 embedding → ChromaDB cosine similarity → top-12 candidates
    │
    ├─► BM25Retriever (keyword search, built from HTML at startup, no DB required)
    │       exact term matching → top-12 candidates
    │
    └─► RRF Fusion (Reciprocal Rank Fusion, rank-based merge)
            │
            ├─► Optional CrossEncoder reranker (--rerank)
            │
            └─► top-6 chunks → DeepSeek LLM → RAPID module output
```

RRF score formula: `score(d) = sum(weight / (60 + rank(d)))` across all
retrievers. Equal weights by default; `--bm25-weight` can be raised for queries
containing exact RAPID instruction names (e.g. `MoveL`, `WaitDI`, `SetDO`).

---

## File Structure

```
build_rapid_index.py            Build original single-collection vector index
build_rapid_index_segmented.py  Build segmented three-collection vector index
generate_rapid.py               Generate RAPID code using original pipeline
generate_rapid_hybrid.py        Generate RAPID code using hybrid retrieval

rapid_rag/
  loaders.py          Discover HTML manual files from extracted CHM directories
  parser.py           Parse ABB HTML manual structure (blocklabel sections)
  chunker.py          Text splitting, stable ID generation, segment classification
  code_detector.py    RAPID code-block detection for safer chunk boundaries
  embeddings.py       Load BAAI/bge-m3 multilingual embedding model
  vectorstore.py      ChromaDB collection creation and batch write
  retriever.py        RapidRetriever (single collection) + SegmentedRetriever (3 collections)
  bm25_retriever.py   BM25 keyword retriever built on-the-fly from HTML files
  hybrid_retriever.py RRF fusion of vector and BM25 results
  reranker.py         Optional CrossEncoder reranking for retrieved chunks
  prompts.py          LLM prompt construction from retrieved context
```

---

## Environment Setup

```bash
conda create -n abb python=3.11 -y
conda activate abb
pip install sentence-transformers chromadb beautifulsoup4 lxml python-dotenv openai rank-bm25
```

Create a `.env` file in the project root:

```
DEEPSEEK_API_KEY=your_key_here
```
