#!/usr/bin/env bash
# Quantize ANY Hugging Face causal-LM to a llama.cpp GGUF (default Q4_K_M) using
# the exact recipe behind our frozen qwen25coder7b-Q4_K_M.gguf, so a teammate can
# drop in a different base model and get a folder-local quantized model.
#
# Usage:
#   local/quantize_model.sh <hf_model_id_or_path> [out_basename] [quant]
# Examples:
#   local/quantize_model.sh Qwen/Qwen2.5-Coder-7B-Instruct qwen25coder7b Q4_K_M
#   local/quantize_model.sh /path/to/local/hf/snapshot mymodel Q5_K_M
#
# Requirements:
#   - pip install gguf        (converter dep; in requirements-local.txt)
#   - llama.cpp source for convert_hf_to_gguf.py: set LLAMA_CPP_DIR
#     (default: ./llama.cpp, else ../llama-infer-opt). The quantizer binary
#     ./bin/llama-quantize is bundled in this folder.
set -euo pipefail

MODEL="${1:?usage: quantize_model.sh <hf_model_id_or_path> [out_basename] [quant]}"
OUT_BASE="${2:-$(basename "$MODEL" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9')}"
QUANT="${3:-Q4_K_M}"

HERE="$(cd "$(dirname "$0")/.." && pwd)"          # repo root
MODELS_DIR="$HERE/models"; mkdir -p "$MODELS_DIR"
QUANT_BIN="$HERE/bin/llama-quantize"
export HF_HUB_DISABLE_XET=1                        # xet downloads stall on this box

# locate convert_hf_to_gguf.py
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HERE/llama.cpp}"
[ -f "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" ] || LLAMA_CPP_DIR="$HERE/../llama-infer-opt"
CONVERT="$LLAMA_CPP_DIR/convert_hf_to_gguf.py"
[ -f "$CONVERT" ] || { echo "ERROR: convert_hf_to_gguf.py not found. Set LLAMA_CPP_DIR to a llama.cpp checkout."; exit 1; }
[ -x "$QUANT_BIN" ] || { echo "ERROR: $QUANT_BIN missing. Build llama.cpp and copy build/bin/* into ./bin/."; exit 1; }

F16="$MODELS_DIR/${OUT_BASE}-f16.gguf"
OUT="$MODELS_DIR/${OUT_BASE}-${QUANT}.gguf"

echo "[1/2] convert $MODEL -> $F16 (f16)"
python "$CONVERT" "$MODEL" --outfile "$F16" --outtype f16

echo "[2/2] quantize -> $OUT ($QUANT)"
"$QUANT_BIN" "$F16" "$OUT" "$QUANT"

echo "done: $OUT"
ls -lh "$OUT" | awk '{print $5, $9}'
echo "(the f16 intermediate $F16 can be deleted to save disk)"
