"""
Interactive RAPID code generator.
Models loaded once, then accepts queries in a loop.

Usage:
    python rapid_chat.py                    # default: hybrid mode
    python rapid_chat.py --mode baseline    # baseline RAG
    python rapid_chat.py --mode hybrid      # hybrid RAG
    python rapid_chat.py --mode graph       # graph + closed-loop RAG
    python rapid_chat.py --mode no_rag      # no retrieval, direct LLM

Type 'quit' to exit.
"""

import argparse
import os
import time

from dotenv import load_dotenv
load_dotenv()

# ─────────────────────────────────────────────
# ARGS
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["baseline", "hybrid", "graph", "no_rag"], default="hybrid")
args = parser.parse_args()

print(f"Mode: {args.mode}")
print("Loading models (one time only)...")

# ─────────────────────────────────────────────
# PATCH EMBEDDING TO USE CACHE
# ─────────────────────────────────────────────
if args.mode != "no_rag":
    from rapid_rag.embeddings_cached import preload_embedding_model
    from rapid_rag.embeddings import DEFAULT_EMBEDDING_MODEL
    import rapid_rag.embeddings as _emb

    embed_model = preload_embedding_model()
    _emb.load_embedding_model = lambda model_name=None: embed_model

# ─────────────────────────────────────────────
# LOAD RETRIEVER BASED ON MODE
# ─────────────────────────────────────────────
from rapid_rag.loaders import DEFAULT_DOC_DIRS, DEFAULT_MANUAL_ROOT, discover_manual_dirs
from rapid_rag.prompts import rapid_generation_prompt
from openai import OpenAI

manuals = discover_manual_dirs(DEFAULT_MANUAL_ROOT, ["en"], list(DEFAULT_DOC_DIRS), None)

retriever = None
graph_retriever = None

if args.mode == "baseline":
    from rapid_rag.retriever import RapidRetriever
    retriever = RapidRetriever("rapid_chroma_db_all_en", "rapid_manual", DEFAULT_EMBEDDING_MODEL)

elif args.mode == "hybrid":
    from rapid_rag.hybrid_retriever_cached import CachedHybridRetriever
    retriever = CachedHybridRetriever(db_dir="rapid_chroma_db_segmented", manuals=manuals)

elif args.mode == "graph":
    from rapid_rag.graph_retriever import SegmentedGraphRetriever
    graph_retriever = SegmentedGraphRetriever(
        db_dir="rapid_chroma_db_segmented",
        graph_dir="rapid_graph_all_en",
        seed_top_k=6,
        graph_max_pages=4,
        graph_chunks_per_page=1,
        final_top_k=10,
        graph_hops=1,
    )

client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

SYSTEM_MSG = "You are an expert ABB RAPID programmer. Follow the instructions in the user prompt precisely. Output only valid RAPID code."

print("\n" + "=" * 50)
print(f"  RAPID Code Generator Ready! (mode: {args.mode})")
print("  Type your task, press Enter to generate.")
print("  Type 'quit' to exit.")
print("=" * 50)

# ─────────────────────────────────────────────
# INTERACTIVE LOOP
# ─────────────────────────────────────────────
while True:
    print()
    task = input(">>> ").strip()
    if not task:
        continue
    if task.lower() in ("quit", "exit", "q"):
        print("Bye!")
        break

    t0 = time.time()

    # Retrieve
    if args.mode == "no_rag":
        full_prompt = task
        retrieved = []
    elif args.mode == "graph":
        retrieved = graph_retriever.retrieve(
            task, top_k=10, candidate_k=18,
            language="en", fallback_language="en"
        )
        full_prompt = rapid_generation_prompt(task, retrieved)
    else:
        retrieved = retriever.retrieve(
            task, top_k=8, candidate_k=18,
            language="en", fallback_language="en"
        )
        full_prompt = rapid_generation_prompt(task, retrieved)

    t_retrieve = time.time()

    # Generate
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": full_prompt}
        ],
        temperature=0.1
    )
    t_generate = time.time()

    code = response.choices[0].message.content.strip()
    if code.startswith("```"):
        lines = code.split("\n")
        code = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])

    print("\n===== Generated RAPID =====")
    print(code)
    print(f"\n----- Timing -----")
    print(f"  Retrieval:  {t_retrieve - t0:.2f}s")
    print(f"  Generation: {t_generate - t_retrieve:.2f}s")
    print(f"  Total:      {t_generate - t0:.2f}s")
    print(f"  Sources:    {len(retrieved)} chunks")