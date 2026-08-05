# Thor benchmark — qwen25coder14b-Q3_K_M.gguf

Tasks: 8/8 completed. Greedy. HEADLINE metric = **structural validity** (interim proxy, not compile-rate/Pass@1). `mk`/`score` are marker-based and RETRACTED per §3.2.5 — advisory only, not for conclusions.

| Task | ptok | TTFT s | tok/s | total s | **struct** | mk (adv.) | ~~score~~ |
|---|---|---|---|---|---|---|---|
| pick_place | 3609 | 2.989 | 32.9 | 11.89 | OK | 16/0 | 100 |
| approach_grasp | 4025 | 3.054 | 32.4 | 10.89 | OK | 11/4 | 60 |
| movej_movel | 3990 | 3.091 | 30.8 | 11.75 | OK | 11/0 | 100 |
| io_pulse | 3144 | 2.401 | 33.0 | 4.49 | OK | 6/0 | 90 |
| init_home | 3630 | 2.615 | 32.9 | 5.87 | OK | 6/0 | 90 |
| above_pick_down | 4514 | 3.344 | 32.0 | 15.34 | x | 8/0 | 40 |
| palletize | 3050 | 2.349 | 31.6 | 14.48 | x | 1/0 | 5 |
| home_init_tool | 3706 | 2.592 | 32.3 | 6.28 | x | 8/0 | 40 |

## Summary
- **Structural validity: 5/8 = 62%** of tasks  ← HEADLINE quality metric
- Mean TTFT: **2.8 s**
- Mean decode: **32.24 tok/s**
- Mean end-to-end: **10.12 s**
- ~~Mean marker score: 65.62/100~~ (RETRACTED §3.2.5 — marker-based, do NOT use in conclusions)
