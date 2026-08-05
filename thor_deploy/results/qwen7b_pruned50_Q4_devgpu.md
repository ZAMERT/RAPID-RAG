# Thor benchmark — qwen25coder7b-pruned50-Q4_K_M.gguf

Tasks: 8/8 completed. Greedy. HEADLINE metric = **structural validity** (interim proxy, not compile-rate/Pass@1). `mk`/`score` are marker-based and RETRACTED per §3.2.5 — advisory only, not for conclusions.

| Task | ptok | TTFT s | tok/s | total s | **struct** | mk (adv.) | ~~score~~ |
|---|---|---|---|---|---|---|---|
| pick_place | 3609 | 1.558 | 65.4 | 7.43 | OK | 48/0 | 100 |
| approach_grasp | 4025 | 1.327 | 66.0 | 7.15 | x | 9/0 | 40 |
| movej_movel | 3990 | 1.237 | 66.5 | 7.01 | x | 16/0 | 40 |
| io_pulse | 3144 | 0.885 | 65.8 | 2.21 | x | 6/0 | 30 |
| init_home | 3630 | 1.04 | 67.3 | 6.74 | x | 2/0 | 10 |
| above_pick_down | 4514 | 1.426 | 65.4 | 4.82 | x | 11/0 | 40 |
| palletize | 3050 | 0.961 | 64.9 | 6.87 | x | 15/0 | 40 |
| home_init_tool | 3706 | 1.134 | 65.7 | 6.98 | x | 2/0 | 10 |

## Summary
- **Structural validity: 1/8 = 12%** of tasks  ← HEADLINE quality metric
- Mean TTFT: **1.2 s**
- Mean decode: **65.88 tok/s**
- Mean end-to-end: **6.15 s**
- ~~Mean marker score: 38.75/100~~ (RETRACTED §3.2.5 — marker-based, do NOT use in conclusions)
