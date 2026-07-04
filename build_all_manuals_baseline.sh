#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOC_ROOT="$ROOT_DIR/rapid_docs/ABB.RobotWareDoc.OmniCore-7.10/Documentation/en"
RSPAK="$ROOT_DIR/ABB.RobotWareDoc.OmniCore-7.10.rspak"
DB_DIR="${DB_DIR:-rapid_chroma_db_all_en}"
COLLECTION="${COLLECTION:-rapid_manual}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v 7z >/dev/null 2>&1; then
  echo "ERROR: 7z is required to extract CHM files." >&2
  exit 1
fi

if [[ ! -d "$DOC_ROOT" ]]; then
  if [[ ! -f "$RSPAK" ]]; then
    echo "ERROR: Cannot find $RSPAK" >&2
    exit 1
  fi
  echo "Extracting rspak to rapid_docs..."
  unzip -q "$RSPAK" -d "$ROOT_DIR/rapid_docs"
fi

manual_specs=(
  "3HAC065038_TRM_RAPID_RW_7-en.chm:rapid_manual_html"
  "3HAC065039_TRM_RAPID_Kernel_RW_7-en.chm:rapid_kernel"
  "3HAC065040_RAPID_Overview_RW_7-en.chm:rapid_overview"
  "3HAC065041_TRM_System_parameters_RW_7-en.chm:system_parameters"
  "3HAC066554_AM_Controller_software_OmniCore-en.chm:controller_software"
  "3HAC066558_AM_PROFINET_Controller_Device_RW_7-en.chm:profinet_controller_device"
  "3HAC066559_AM_Functional_safety_and_SafeMove_for_OmniCore-en.chm:functional_safety_safemove"
  "3HAC082346_AM_IOE_RW_7-en.chm:io_engineering"
)

manual_dirs=()
for spec in "${manual_specs[@]}"; do
  chm="${spec%%:*}"
  out_dir="${spec##*:}"
  chm_path="$DOC_ROOT/$chm"
  html_dir="$DOC_ROOT/$out_dir"

  if [[ ! -f "$chm_path" ]]; then
    echo "ERROR: Missing CHM: $chm_path" >&2
    exit 1
  fi

  if [[ ! -d "$html_dir" || -z "$(find "$html_dir" -maxdepth 1 -name '*.html' -print -quit)" ]]; then
    echo "Extracting $chm -> $out_dir"
    mkdir -p "$html_dir"
    7z x -y "$chm_path" -o"$html_dir" >/dev/null
  else
    echo "Using existing extracted HTML: $out_dir"
  fi

  manual_dirs+=("$html_dir")
done

first=1
for manual_dir in "${manual_dirs[@]}"; do
  if [[ "$first" -eq 1 ]]; then
    echo "Building baseline DB from $(basename "$manual_dir") with reset..."
    "$PYTHON_BIN" "$ROOT_DIR/build_rapid_index.py" \
      --manual-dir "$manual_dir" \
      --db-dir "$DB_DIR" \
      --collection "$COLLECTION"
    first=0
  else
    echo "Appending baseline DB with $(basename "$manual_dir") using --no-reset..."
    "$PYTHON_BIN" "$ROOT_DIR/build_rapid_index.py" \
      --manual-dir "$manual_dir" \
      --db-dir "$DB_DIR" \
      --collection "$COLLECTION" \
      --no-reset
  fi
done

echo "Done. Baseline combined DB: $ROOT_DIR/$DB_DIR"
