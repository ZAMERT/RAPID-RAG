# Embedding a Local 4-bit Model into the RAPID-RAG Pipeline

This document explains how the RAPID-RAG pipeline runs **fully offline** on a
local quantized model (llama.cpp GGUF) instead of the DeepSeek cloud API, how to
quantize and drop in a different base model, and how to run the whole loop from
**this folder alone**.

TL;DR — from a clean checkout with the `.gguf` placed in `models/`:
```bash
pip install -r requirements-local.txt          # + a CUDA-matched torch (see that file)
python chat_rapid.py                            # <- just chat: type a task, get RAPID code (offline)
# or: bash local/run_local.sh                   # equivalent; run_rapid_llama REPL with server logs
```

**`chat_rapid.py`** is the simplest entry point: one file, zero config. It finds
`models/*.gguf`, builds/loads the index, starts/stops the local server quietly,
and opens a **conversational** chat — talk normally, ask for RAPID and it writes
it, replies in your language, keeps multi-turn history, streams live, grounds on
your indexed docs. Commands: `:quit` (also `quit`/`exit`/`退出`), `:reset` (clear
history), `:sources` (show retrieved evidence), `:help`. Ctrl-C stops a reply,
Ctrl-D exits.

---

## 1. How the local model plugs in (the mechanism)

The generator talks to the LLM through an **OpenAI-compatible client**
(`rapid_rag/llm.py`). The endpoint is decided entirely by one env var — no code
change is needed to switch cloud↔local:

```python
# rapid_rag/llm.py  (DeepSeekLLM.__init__)
base_url = base_url or os.getenv("OPENAI_BASE_URL") or "https://api.deepseek.com"
self.is_deepseek = "deepseek.com" in base_url        # gates DeepSeek-only params
self.client = OpenAI(api_key=api_key or "dummy", base_url=base_url)
```

- **Cloud (baseline):** `OPENAI_BASE_URL` unset → DeepSeek; `extra_body`
  (thinking / reasoning_effort) is sent.
- **Local:** point `OPENAI_BASE_URL` at a llama.cpp server
  (`http://127.0.0.1:8080/v1`). `is_deepseek` becomes `False`, so the
  DeepSeek-only `extra_body` is **automatically dropped** (llama.cpp would reject
  it), and the request is a plain OpenAI chat completion.

`run_rapid_llama.py` automates the local path end-to-end: it launches
`llama-server`, waits for `/health`, sets `OPENAI_BASE_URL` to the server, builds
the hybrid retriever once, and runs a REPL (`run_rapid_llama.py:306-333`). The
server lifecycle (start/stop) is managed for you.

### The one code change for local models: fence-stripping
Local code models often wrap output in Markdown fences (```` ```RAPID ````) even
when told not to. The strict validator (`rapid_rag/validator.py`) would flag that
and burn repair loops. So `rapid_rag/llm.py` strips a leading ```` ```lang ````
and trailing ```` ``` ``` — **only on the local (non-DeepSeek) path**:

```python
content = message.content or ""
if not self.is_deepseek:
    content = _strip_code_fences(content)     # cloud output is byte-identical
```

Everything else (retrieval, RRF, prompts, validator, closed-loop repair) is
unchanged.

---

## 2. Greedy / determinism

WP1 sends no `temperature`, so the **server default** applies. `run_local.sh`
starts the server with `--temp 0` (greedy) for reproducible output. Override via
`NCTX`/`NGL` env or by editing the `--llama-extra` string.

---

## 3. Self-contained run from this folder

`local/run_local.sh` does everything:
1. If no index exists, builds a **demo corpus** (`local/build_demo_corpus.py`, 18
   hand-written but correct RAPID reference pages) and the segmented Chroma index.
   *(Replace with the real ABB manuals — see §5 — for production retrieval.)*
2. Starts the bundled `bin/llama-server` on `models/qwen25coder7b-Q4_K_M.gguf`.
3. Opens the hybrid-RAG REPL. Type a task, get a full `MODULE … ENDMODULE`.

Layout used:
```
models/qwen25coder7b-Q4_K_M.gguf   # the frozen 4-bit model (distributed out-of-band; gitignored)
bin/llama-server (+ *.so)          # llama.cpp CUDA build (gitignored)
rapid_chroma_db_segmented/         # built on first run (gitignored)
rapid_docs/…                       # demo corpus, or your real manuals (gitignored)
```

> **Why the model isn't in git:** it is 4.4 GB — far over GitHub's 100 MB file
> limit. It is distributed separately and dropped into `models/`. `models/`,
> `bin/`, and `*.gguf` are gitignored so the repo stays code-only.

### Manual run (equivalent to run_local.sh)
```bash
python local/build_demo_corpus.py
python build_rapid_index_segmented.py --db-dir rapid_chroma_db_segmented
python run_rapid_llama.py \
  --llama-server ./bin/llama-server \
  --model ./models/qwen25coder7b-Q4_K_M.gguf \
  --served-model-name qwen25coder7b \
  --llama-extra "-c 8192 -ngl 99 --temp 0"
```

---

## 4. Quantize a DIFFERENT base model

To use another Hugging Face causal-LM with our exact recipe:
```bash
# needs a llama.cpp checkout for the converter (set LLAMA_CPP_DIR); bin/llama-quantize is bundled
LLAMA_CPP_DIR=/path/to/llama.cpp \
  local/quantize_model.sh <hf_model_id_or_path> <out_basename> Q4_K_M
# -> writes models/<out_basename>-Q4_K_M.gguf
MODEL_GGUF=models/<out_basename>-Q4_K_M.gguf bash local/run_local.sh
```
It runs `convert_hf_to_gguf.py` (f16) then `llama-quantize` to the chosen type
(Q4_K_M by default; Q5_K_M/Q6_K/etc. also work). This is the same pipeline that
produced our frozen `qwen25coder7b-Q4_K_M.gguf`.

---

## 5. Use the real ABB manuals — read once, reuse offline

The docs are **indexed once** into `rapid_chroma_db_segmented/` (vector + keyword);
each query then retrieves only the relevant chunks — the model never re-reads the
whole manual. Two ways to get the real index in place:

**A) Drop in a prebuilt index (recommended, no re-embedding).** Unzip a shipped
`rapid_chroma_db_segmented/` into the repo root. `chat_rapid.py` retrieves from
the index **alone** — it rebuilds BM25 from the chunk text stored inside the index
(`local/index_retriever.HybridFromIndex`), so **no source HTML is needed**. The
index must have been built with the same embedder (bge-m3, 1024-dim).
```bash
python3 -c "import zipfile; zipfile.ZipFile('rapid_chroma_db_segmented.zip').extractall('.')"
python chat_rapid.py
```

**B) Build from source manuals.** Place the extracted OmniCore HTML under
`rapid_docs/ABB.RobotWareDoc.OmniCore-7.10/Documentation/en/{rapid_manual_html,rapid_kernel,rapid_overview}/`,
then index once:
```bash
python build_rapid_index_segmented.py --db-dir rapid_chroma_db_segmented
```

Either way the index is built once and reused on every offline run. Retrieval/
quality figures are only meaningful on the real manuals + a wired-in RAPID benchmark.

---

## 6. Offline verification

The loop makes **zero external calls** once the index is built and the server is
up — the only endpoint is `127.0.0.1:8080`. Verify with the socket-audit method
in `../results/wp2_offline_proof.py` (proven: only `('127.0.0.1', 8080)`), or run
under `HF_HUB_OFFLINE=1` and confirm generation still succeeds.

---

## 7. Cloud ↔ local flip (one variable)

```bash
# LOCAL:  bash local/run_local.sh          (sets OPENAI_BASE_URL internally)
# CLOUD:  unset OPENAI_BASE_URL; export DEEPSEEK_API_KEY=...; python generate_rapid_hybrid.py "<task>"
```

---

## 8. Measured performance (dev-GPU: RTX 5070 Ti 12 GB, sm_120; PROXY quality)

Local 4-bit vs DeepSeek cloud on 6 RAPID tasks (~1.6k-token RAG prompts, greedy):

| Backend | TTFT | decode tok/s | e2e | VRAM |
|---|---|---|---|---|
| local (Q4_K_M) | 0.27 s | 75.6 | 2.93 s | 6.7 GB (embedder on CPU) / 9.1 GB (embedder on GPU) |
| cloud (deepseek-chat) | 1.90 s | 109 | 3.38 s | — |

- **Offline** ✅, **latency** ✅ (local TTFT ~7× better), **memory** ✅ ≤8 GB when
  bge-m3 runs on CPU (`CUDA_VISIBLE_DEVICES=""` for the pipeline process; the
  server keeps the GPU) for ~+0.2 s e2e.
- **Quality** is the interim structural proxy only (validator + RAPID markers) on
  a stand-in corpus — *not* compile-rate/Pass@1, and *not* a model verdict.
  Full numbers: `../results/integration_local_vs_cloud.md`,
  `../results/integration.csv`.

---

## 9. Files in this integration
- `rapid_rag/llm.py` — env-based endpoint (already present) + local-only
  fence-strip (the code change).
- `run_rapid_llama.py` — local server lifecycle + RAG REPL (already present).
- `chat_rapid.py` — one-file zero-config offline chat: type a task, get RAPID.
- `local/run_local.sh` — one-command self-contained run.
- `local/quantize_model.sh` — quantize any HF model → GGUF (our recipe).
- `local/build_demo_corpus.py` — demo RAPID corpus so the loop runs without the
  proprietary manuals.
- `requirements-local.txt` — local-path deps.
- `models/`, `bin/` — the 4-bit model + llama.cpp binaries (gitignored,
  distributed out-of-band).
