#!/usr/bin/env bash
# One-command self-contained local run: builds the demo index if missing, then
# starts the bundled llama-server on the folder-local 4-bit model and enters the
# hybrid-RAG REPL. Everything stays on 127.0.0.1 (offline).
#
# Usage:  local/run_local.sh
# Env overrides:
#   MODEL_GGUF   (default: models/qwen25coder7b-Q4_K_M.gguf)
#   LLAMA_SERVER (default: bin/llama-server)
#   NCTX / NGL   (default: 8192 / 99)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"

MODEL_GGUF="${MODEL_GGUF:-models/qwen25coder7b-Q4_K_M.gguf}"
LLAMA_SERVER="${LLAMA_SERVER:-bin/llama-server}"
NCTX="${NCTX:-8192}"; NGL="${NGL:-99}"
DB_DIR="rapid_chroma_db_segmented"
export HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost

[ -f "$MODEL_GGUF" ] || { echo "ERROR: model not found: $MODEL_GGUF
  Place the distributed .gguf in ./models/, or build one with local/quantize_model.sh"; exit 1; }
[ -x "$LLAMA_SERVER" ] || { echo "ERROR: llama-server not found/executable: $LLAMA_SERVER"; exit 1; }

# Build the demo corpus + index on first run (real ABB manuals go under rapid_docs/ instead).
if [ ! -d "$DB_DIR" ]; then
  echo "[setup] no index found -> building demo corpus + segmented index (downloads bge-m3 once)"
  python local/build_demo_corpus.py
  python build_rapid_index_segmented.py --db-dir "$DB_DIR"
fi

echo "[run] starting local llama-server on $MODEL_GGUF and entering RAG REPL"
exec python run_rapid_llama.py \
  --llama-server "$LLAMA_SERVER" \
  --model "$MODEL_GGUF" \
  --served-model-name qwen25coder7b \
  --llama-extra "-c $NCTX -ngl $NGL --temp 0"
