#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DB_DIR="${DB_DIR:-/root/autodl-tmp/rapid_chroma_db_segmented_all_en}"
OUT_DIR="${OUT_DIR:-closed_loop_outputs_segmented}"
TOP_K="${TOP_K:-8}"
CANDIDATE_K="${CANDIDATE_K:-18}"
VECTOR_WEIGHT="${VECTOR_WEIGHT:-1}"
BM25_WEIGHT="${BM25_WEIGHT:-0}"
MAX_LOOP="${MAX_LOOP:-2}"
THINKING="${THINKING:-disabled}"
MODEL="${MODEL:-deepseek-v4-flash}"

if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "ERROR: DEEPSEEK_API_KEY is not set." >&2
  exit 1
fi

if [[ ! -d "$DB_DIR" ]]; then
  echo "ERROR: DB_DIR does not exist: $DB_DIR" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

common_args=(
  --db-dir "$DB_DIR"
  --doc-dirs rapid_manual_html rapid_kernel rapid_overview system_parameters controller_software profinet_controller_device functional_safety_safemove io_engineering
  --vector-weight "$VECTOR_WEIGHT"
  --bm25-weight "$BM25_WEIGHT"
  --top-k "$TOP_K"
  --candidate-k "$CANDIDATE_K"
  --thinking "$THINKING"
  --model "$MODEL"
  --max-loop "$MAX_LOOP"
  --show-trace
)

queries=(
"Generate RAPID code to move linearly to robtarget pPick, close digital output doGrip, move to pPlace, open doGrip, then return home."
"Generate RAPID code that waits for digital input diStart to become 1, then moves to pReady and sets digital output doDone."
"Generate RAPID code for a loop over five pick targets p1 to p5, skipping a pick when digital input diPartOK is 0."
"Generate RAPID code using an interrupt from digital input diStop, connected to a TRAP routine that stops motion safely."
"Generate RAPID code showing path recovery after an error during motion using StorePath and RestoPath if supported by retrieved evidence."
"Generate RAPID code that uses MoveL with a user-provided tool toolGripper and workobject wobjFixture."
"Generate RAPID code for synchronized motion start and stop using SyncMoveOn and SyncMoveOff if supported by retrieved evidence."
"Generate RAPID code to send and receive a string over a socket connection."
"Generate RAPID code that packs numeric data into rawbytes and unpacks it again."
"Generate RAPID code that shows a simple UI message box and branches depending on the user response."
)

cd "$ROOT_DIR"

for i in "${!queries[@]}"; do
  index=$((i + 1))
  id=$(printf "q%02d" "$index")
  output_path="$OUT_DIR/${id}.txt"
  echo "[$id] Running closed-loop query..."
  "$PYTHON_BIN" generate_rapid_hybrid_closed_loop.py "${common_args[@]}" "${queries[$i]}" > "$output_path"
  echo "[$id] Wrote $output_path"
done

echo "Done. Outputs: $ROOT_DIR/$OUT_DIR"
