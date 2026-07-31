# Offline RAPID Assistant on Jetson Thor — Results Compilation

All results since bring-up on the Jetson Thor edge device. Two parts:
(A) engineering/qualitative results from the bring-up, (B) the quantitative
benchmark (8-task RAPID proxy, greedy decoding), including dev-GPU runs measured
for cross-hardware / cross-scale context.

> **Metric (headline = structural validity).** The reported metric is
> **structural validity** = fraction of the 8 tasks whose output passes the RAPID
> structural validator (MODULE/PROC/ENDPROC balanced, no code fences/prose). This
> is still a proxy — **not** a RAPID compiler pass-rate (Pass@1) — but it is the
> defensible one.
>
> **Marker counts are NOT used for any quality conclusion.** The idiom-marker
> proxy (and the composite `60·struct + min(40,5·pos) − 10·neg` score built on it)
> was **retracted in report §3.2.5** and is dropped here. Marker sums are listed
> only as an *advisory* column and, per §3.2.5, **do not enter any comparison or
> conclusion**. This run reproduces exactly why: the 7B accumulates *more* markers
> (Σpos 73) than the 14B (Σpos 70) while being structurally valid on less than half
> as many tasks, and a structurally-**failed** task (`home_init_tool`) scores more
> marker points than several structurally-valid tasks — markers do not track
> correctness.
>
> Same 8 tasks, greedy (temp = 0), same RAG index (4,645 chunks of the real ABB
> OmniCore manuals) for every config, so results are directly comparable.

---

## A. Engineering results (bring-up)

1. **Torch is unusable on Thor → torch-free architecture.** The default PyTorch
   wheel failed at import (`libtorch_cpu.so: undefined symbol: sbgemm_`, an
   OpenBLAS bf16 ABI mismatch) and the CUDA build pulled multi-GB packages. We
   removed torch entirely: retrieval embeddings (bge-m3) are computed by
   **llama.cpp itself** from a GGUF, served over an OpenAI-compatible endpoint.
   - **Verification:** llama.cpp bge-m3 query embeddings are **identical** to the
     sentence-transformers embeddings that built the index (**cosine = 1.0000**),
     so the shipped index and retrieval quality are unchanged — only torch-free.

2. **GPU enablement on Thor (Blackwell iGPU, sm_110).**
   - CUDA 13.0's cuBLAS header is broken for this SM
     (`cudaEmulationSpecialValuesSupport` undefined) → **build llama.cpp with
     CUDA 13.1**, `-DCMAKE_CUDA_ARCHITECTURES=110 -DGGML_CUDA=ON
     -DGGML_CUDA_NO_VMM=ON -DLLAMA_CURL=OFF`.
   - `ggml_cuda_init: operation not supported` / `cudaGetDeviceCount err=801` is a
     **permissions** symptom, not an arch problem: the user must be in the
     `video,render` groups (`sudo usermod -aG video,render <user>` + re-login).
     Confirmed by `sudo llama-server --list-devices` succeeding.

3. **Two-server offline architecture.** One `llama-server` binary runs the LLM
   (`127.0.0.1:8080`) and a second runs the embedder
   (`127.0.0.1:8081 --embedding --pooling cls`). The whole loop makes **zero
   external calls** — only `127.0.0.1`.

4. **Thinking (reasoning) survives 4-bit quantization on the edge.** The quantized
   **gemma-4-E2B-it (Q4_K_M)** retains chain-of-thought reasoning on Thor. With
   `llama-server --jinja --reasoning auto --reasoning-format deepseek`, the model's
   `<think>` block is parsed into a separate `reasoning_content` field, cleanly
   split from the final answer. On a multi-robot pick-ordering prompt it produced a
   structured multi-phase plan (environment modeling → objective → strategy
   [parallel vs serial] → time-ordered execution sequence → validation). This makes
   planning **auditable** and keeps the reasoning trace out of dialogue history.

---

## B. Quantitative benchmark (8 RAPID tasks, greedy)

### Cross-configuration summary

**Headline = structural validity.** The Σmarkers column is advisory only and, per
§3.2.5, **does not enter any conclusion** (kept solely to show it is
non-discriminative).

| Config | Model (4-bit) | Device | TTFT (s) | decode (tok/s) | e2e (s) | **Structural validity** | Σmarkers pos/neg *(advisory, excluded)* |
|---|---|---|---|---|---|---|---|
| **Edge deployment** | Qwen2.5-Coder-14B Q4_K_M | Jetson Thor (iGPU, sm_110) | 4.38 | **19.68** | 14.48 | **7/8 = 88%** | — /0 |
| Dev reference, large | Qwen2.5-Coder-14B Q4_K_M | RTX 5070 Ti 12 GB (sm_120) | 2.77 | 34.09 | 8.12 | **7/8 = 88%** | 70 / 0 |
| Dev reference, small | Qwen2.5-Coder-7B Q4_K_M | RTX 5070 Ti 12 GB (sm_120) | 1.36 | 61.34 | 6.35 | **3/8 = 38%** | 73 / 3 |

Prompt sizes ≈ 3.0–4.5k tokens (RAG-grounded). Both 14B runs fail the same single
task (`home_init_tool`); the 7B additionally fails `pick_place`, `movej_movel`,
`init_home`, `palletize`. **Note the marker paradox: the 7B has the *higher* marker
sum (73 vs 70) yet less than half the structural validity — markers do not track
correctness, confirming the §3.2.5 retraction.**

### Per-task structural validity (pass/fail)

Speed columns kept; the retracted composite score is removed. `mk` = raw marker
counts, shown for transparency only, **not scored**.

**14B on Thor** (deployment config; recovered from run log — 6/8 tasks logged):

| Task | TTFT (s) | tok/s | e2e (s) | **struct** | mk (advisory) |
|---|---|---|---|---|---|
| io_pulse | 3.36 | 19.5 | 6.96 | **OK** | 6/0 |
| init_home | 4.08 | 19.3 | 9.26 | **OK** | 7/0 |
| home_init_tool | 4.20 | 20.6 | 9.83 | **✗** | 7/0 |
| approach_grasp | 4.65 | 19.1 | 16.66 | **OK** | 9/0 |
| movej_movel | 4.62 | 19.2 | 17.60 | **OK** | 11/0 |
| above_pick_down | 5.37 | 19.7 | 19.73 | **OK** | 9/0 |
| *(pick_place, palletize: not in recovered log; summary = 7/8 overall)* | | | | | |

**14B on RTX 5070 Ti** (full 8/8 logged):

| Task | TTFT (s) | tok/s | e2e (s) | **struct** | mk (advisory) |
|---|---|---|---|---|---|
| pick_place | 2.84 | 35.7 | 8.69 | **OK** | 15/0 |
| approach_grasp | 2.92 | 34.5 | 9.27 | **OK** | 9/0 |
| movej_movel | 2.90 | 34.3 | 5.27 | **OK** | 9/0 |
| io_pulse | 2.32 | 34.9 | 4.32 | **OK** | 6/0 |
| init_home | 2.55 | 35.4 | 5.34 | **OK** | 7/0 |
| above_pick_down | 3.20 | 34.2 | 11.46 | **OK** | 9/0 |
| palletize | 2.39 | 32.8 | 13.74 | **OK** | 8/0 |
| home_init_tool | 3.09 | 30.9 | 6.84 | **✗** | 7/0 |

**7B on RTX 5070 Ti** (full 8/8 logged):

| Task | TTFT (s) | tok/s | e2e (s) | **struct** | mk (advisory) |
|---|---|---|---|---|---|
| pick_place | 1.72 | 67.8 | 7.38 | **✗** | 13/0 |
| approach_grasp | 1.28 | 66.4 | 6.08 | **OK** | 10/0 |
| movej_movel | 1.39 | 63.5 | 7.44 | **✗** | 1/0 |
| io_pulse | 1.07 | 61.1 | 2.82 | **OK** | 7/0 |
| init_home | 1.30 | 60.1 | 4.03 | **✗** | 7/0 |
| above_pick_down | 1.69 | 56.3 | 7.27 | **OK** | 13/0 |
| palletize | 1.04 | 61.6 | 7.27 | **✗** | 8/3 |
| home_init_tool | 1.41 | 53.9 | 8.53 | **✗** | 14/0 |

---

## C. Conclusions (for the paper)

1. **Model scale is the dominant factor for RAPID correctness.** On identical
   hardware, RAG, and decoding, going 7B → 14B (both 4-bit) raises **structural
   validity from 3/8 (38%) to 7/8 (88%)** — a 2.3× improvement — at the cost of
   ~1.8× decode speed (61 → 34 tok/s). For a correctness-critical robot-code task,
   the 14B is the right operating point; the 7B is faster but structurally invalid
   on most tasks. (Markers are *not* the basis of this claim — and would in fact
   have wrongly rated the 7B ≈ 14B; see the marker paradox above.)

2. **Correctness is hardware-independent under greedy decoding; only latency
   scales.** The 14B is structurally valid on the **same 7/8** tasks (and fails the
   same one, `home_init_tool`) on Thor and on the dev dGPU — expected, since greedy
   decoding of a fixed quantized model is deterministic. Hardware changes *speed*,
   not *correctness*.

3. **Thor decode is memory-bandwidth-bound (~20 tok/s) and that is expected.** The
   14B on Thor runs at 19.68 tok/s vs 34.09 on the dev dGPU (~1.7× slower). Decode
   of a 14B 4-bit model (~8.4 GB weights/token-step) against Thor's unified
   LPDDR5X (~270 GB/s) is bandwidth-limited: ~8.4 GB / 270 GB/s ≈ **~30 ms/token
   ceiling ≈ ~30 tok/s upper bound**, and measured ~20 tok/s sits just under it.
   This is a property of the memory system, not a misconfiguration. TTFT (prefill)
   is compute-bound and also higher on Thor (4.4 s vs 2.8 s for ~4k-token prompts).

4. **The offline edge pipeline is fully torch-free with no retrieval loss.** bge-m3
   as a GGUF reproduces the index embeddings exactly (cos = 1.0000), so RAG quality
   is preserved end-to-end on hardware where PyTorch does not install.

5. **Reasoning is preserved under 4-bit on the edge**, and can be cleanly separated
   from the answer for auditability (see A.4).

### Open item for a clean "thinking vs no-thinking" claim
The only thinking-capable model in play (gemma-4-E2B) is **small**, so a direct
gemma-thinking vs Qwen-14B-no-thinking comparison **confounds model scale with
thinking**. To isolate the effect of test-time reasoning, benchmark a
thinking-capable model *at comparable scale* (e.g. Qwen3-14B / QwQ-32B) or the same
model with reasoning on/off. gemma-4-E2B is already on Thor — to add its
quantitative row (with the size caveat), run:

```bash
python3 bench_thor.py --model ~/gemma-4-E2B-it-Q4_K_M.gguf \
  --llama-server ~/llama_cuda/bin/llama-server --max-tokens 1024
```
(`--max-tokens` must be larger for a thinking model, since the reasoning trace also
consumes the token budget.)
