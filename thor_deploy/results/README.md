# Local-GPU model comparison — offline RAPID code generation

Benchmark of **different quantized / pruned models** for the offline ABB RAPID
assistant, all run on one **local GPU (NVIDIA RTX 5070 Ti Laptop, 12 GB, sm_120)**.
Purpose: pick the operating point (model size × quantization) that maximizes RAPID
**correctness** for the edge deployment, and document the cost of shrinking the model.

For the edge-device (Jetson Thor) numbers and the full write-up, see
[`../RESULTS_THOR.md`](../RESULTS_THOR.md).

---

## How to read this folder

| File | What it is |
|---|---|
| `qwen14b_Q4_devgpu.{csv,md}` | Qwen2.5-Coder-**14B**, **Q4_K_M** (recommended config) |
| `qwen14b_Q3_devgpu.{csv,md}` | Qwen2.5-Coder-**14B**, **Q3_K_M** (more aggressive quant) |
| `qwen7b_Q4_devgpu.{csv,md}` | Qwen2.5-Coder-**7B**, **Q4_K_M** |
| `qwen7b_pruned50_Q4_devgpu.{csv,md}` | Qwen2.5-Coder-**7B**, 50 % **SparseGPT-pruned** + Q4_K_M |

Each `.csv` has one row per task with `ttft_s`, `decode_tok_s`, `total_s`,
`structure_ok`, marker counts, and the (retracted) score. Each `.md` is the
human-readable summary the harness printed.

---

## Setup (identical for every run)

- **GPU:** NVIDIA RTX 5070 Ti Laptop, 12 GB, Blackwell sm_120.
- **Runtime:** llama.cpp `llama-server`, LLM fully on GPU (`-ngl 99`), bge-m3
  embedder on CPU. Fully offline (`127.0.0.1` only).
- **Task set:** 8 fixed RAPID tasks (pick-place, approach-grasp, MoveJ/MoveL,
  I/O pulse, homing/init, palletize, …), each grounded by the **same** hybrid-RAG
  index (4,645 chunks of the real ABB OmniCore manuals).
- **Decoding:** greedy (`temperature = 0`) → deterministic and comparable.
- **Prompt size:** ≈ 3.0–4.5 k tokens (RAG-grounded).

## Metric (read this before quoting numbers)

- **HEADLINE = structural validity** = fraction of the 8 tasks whose output passes
  the RAPID structural validator (balanced `MODULE/PROC/ENDPROC`, no code fences /
  prose). It is an **interim proxy — not** a RAPID compiler pass-rate (Pass@1).
- The idiom-**marker** counts and the composite `score/100` built on them are
  **retracted (report §3.2.5)** and must **not** be used for any conclusion. They
  remain in the CSVs only for transparency, and this very matrix shows why they are
  misleading (the pruned 7B and dense 7B rack up markers while being structurally
  invalid on most tasks).

---

## Results

| Model | Size | Quant / Prune | decode (tok/s) | TTFT (s) | e2e (s) | **Structural validity** |
|---|---|---|---|---|---|---|
| Qwen2.5-Coder-14B | 14B | Q4_K_M | 34.1 | 2.77 | 8.12 | **7/8 = 88 %** ✅ |
| Qwen2.5-Coder-14B | 14B | Q3_K_M | 32.2 | 2.80 | 10.12 | **5/8 = 62 %** |
| Qwen2.5-Coder-7B | 7B | Q4_K_M | 61.3 | 1.36 | 6.35 | **3/8 = 38 %** |
| Qwen2.5-Coder-7B | 7B | pruned 50 % + Q4_K_M | 65.9 | 1.20 | 6.15 | **1/8 = 12 %** |

Per-task failures (which task each model gets structurally wrong):

| Model | Fails on |
|---|---|
| 14B Q4_K_M | `home_init_tool` |
| 14B Q3_K_M | `above_pick_down`, `palletize`, `home_init_tool` |
| 7B Q4_K_M | `pick_place`, `movej_movel`, `init_home`, `palletize`, `home_init_tool` |
| 7B pruned50 Q4_K_M | all except `pick_place` |

`home_init_tool` is failed by **every** model — it is the hardest task in the set
(a good candidate for future prompt/RAG work).

---

## Conclusions

1. **Model size dominates correctness.** 7B → 14B (both Q4_K_M) raises structural
   validity from 38 % to 88 % (2.3×). The 14B is ~1.8× slower to decode but is the
   only config that is reliably correct — the right operating point for a
   correctness-critical robot-code task.
2. **Quantization has a real quality cost below 4-bit.** Same 14B model, Q4 → Q3
   drops validity 88 % → 62 % for almost no speed gain (34 → 32 tok/s). **Stay at
   Q4_K_M**; Q3 is not worth it here.
3. **50 % pruning is a bad trade.** The pruned 7B is barely faster than the dense
   7B (66 vs 61 tok/s, same 4-bit size class) but collapses to 12 % validity. This
   confirms the parked WP2 finding that pruning is dominated by quantization for
   this workload.
4. **Correctness is deterministic / hardware-independent under greedy decoding.**
   The same 14B-Q4 gives 88 % here and 88 % on Jetson Thor (see `../RESULTS_THOR.md`);
   hardware changes *speed*, not *correctness*.

**Recommendation:** deploy **Qwen2.5-Coder-14B Q4_K_M**. It is the correctness
leader, fits the edge device at ~8.4 GB, and its speed is bandwidth-bound but
acceptable (~20 tok/s on Thor, ~34 on this dev GPU).

---

## Reproduce

```bash
# from the thor_deploy/ folder, with a CUDA llama-server and the GGUF on disk:
python3 bench_thor.py \
  --model <path/to/model.gguf> \
  --llama-server <path/to/llama-server> \
  --embed-model models/bge-m3-f16.gguf \
  --ngl 99 --embed-ngl 0 --max-tokens 384
# writes bench_results.csv / bench_results.md; rename per model as in this folder.
```
Same 8 tasks, same index, greedy — so any new model is directly comparable to the
rows above.
