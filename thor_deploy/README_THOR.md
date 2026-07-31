# RAPID offline assistant — Jetson Thor (torch-free)

Self-contained RAG + chat over ABB RAPID manuals, fully offline. **No torch, no
sentence-transformers** — retrieval embeddings are computed by llama.cpp itself
(bge-m3 GGUF), so the only Python deps are lightweight. Copy this folder to Thor
and run.

## What's in here
```
chat_rapid.py                 # conversational chat (start here)
bench_thor.py                 # benchmark: speed + explicit quality score
rapid_rag/                    # RAG package: prompts, validator, (chunker/parser for rebuilds)
local/index_retriever.py      # torch-free hybrid retrieval (vector via llama.cpp + BM25 + RRF)
rapid_markers.py              # RAPID quality markers (for scoring)
rapid_chroma_db_segmented/    # PREBUILT index of the real ABB manuals (4,645 chunks)
models/bge-m3-f16.gguf        # the embedder as GGUF (run by llama.cpp — no torch)
requirements-local.txt        # torch-free Python deps
```
NOT included (already on Thor): the LLM GGUF and the `llama.cpp` build.

## How it works
Two llama.cpp servers are started for you (same `llama-server` binary):
- **LLM** on `127.0.0.1:8080` — your `qwen25coder14b-Q4_K_M.gguf`.
- **Embedder** on `127.0.0.1:8081` — `models/bge-m3-f16.gguf` (`--embedding --pooling cls`).
Query embeddings from llama.cpp are **identical** to the ones that built the index
(verified cos = 1.0000), so retrieval is unchanged — just torch-free.

## Install deps (torch-free — quick, ~50 MB)
```bash
# a venv is fine; NO torch/sentence-transformers needed
python3 -m pip install openai chromadb rank_bm25 requests beautifulsoup4 lxml
#   (add --break-system-packages if not using a venv on Ubuntu 24.04)
```
If you already made a venv, just: `pip install requests` (the rest you likely have).

## Run the chat
```bash
cd ~/capstone/thor_deploy
python3 chat_rapid.py
```
Auto-detects the LLM (`~/capstone/*.gguf`), the server (`~/llama.cpp/build/bin/llama-server`),
and the embedder (`models/bge-m3-f16.gguf`). Talk normally or ask for RAPID code;
replies stream in your language. Commands: `:quit`/`quit`/`退出`, `:reset`,
`:sources`, `:help`. Ctrl-C stops a reply, Ctrl-D exits.

## Thinking / reasoning models
The chat auto-supports **thinking models** (Qwen3/QwQ/DeepSeek-R1, and thinking-
capable Gemma). The server is always started with `--jinja --reasoning auto
--reasoning-format deepseek`, so any `<think>` block is split into a separate
reasoning stream. In the chat you'll see the reasoning **dimmed under 🤔**, then
the final answer under 🤖. Only the answer is kept in multi-turn history.
```bash
python3 chat_rapid.py                 # shows reasoning (dimmed) + answer
python3 chat_rapid.py --hide-think    # only the final answer
```
Non-thinking models (e.g. qwen2.5-coder) are unaffected — they emit no reasoning,
so you just get the answer. For a thinking model, raise `bench_thor.py --max-tokens`
(e.g. 1024) since the think block also consumes the token budget.

## Run the benchmark (speed + explicit score)
```bash
python3 bench_thor.py
```
Prints a per-task table + summary and writes `bench_results.csv` / `.md`:
- **Speed**: prompt tokens, TTFT, decode tok/s, end-to-end.
- **Quality (interim PROXY, not compile-rate/Pass@1)**: `structure_ok` (RAPID
  validator), idiomatic-RAPID markers, **score /100** = `60·structure_ok + min(40,5·pos) − 10·neg`.
- Dev-box 7B reference: ~67 tok/s, ~12% structural, score ~31/100. The 14B should
  do better — report what Thor gives.

## If CUDA doesn't work on Thor
Earlier the server showed `ggml_cuda_init: failed ... operation not supported`.
That's llama.cpp's CUDA (separate from Python). If it can't use the GPU, run both
models on CPU:
```bash
python3 chat_rapid.py --ngl 0 --embed-ngl 0
python3 bench_thor.py  --ngl 0 --embed-ngl 0
```
(14B on CPU is slow but works; bge-m3 on CPU is fast.) If the GPU works, omit these.
You can also split: LLM on GPU, embedder on CPU: `--ngl 99 --embed-ngl 0`.

## Notes
- The LLM is swappable — point `--model` at any GGUF; the index/embedder are independent.
- To rebuild the index from new manuals you'd need `sentence-transformers` (torch) OR
  re-embed with the bge-m3 GGUF; ask if you need that. For running the shipped
  index, nothing extra is required.
