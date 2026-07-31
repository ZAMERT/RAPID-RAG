# Thor benchmark — qwen25coder7b-Q4_K_M.gguf

Tasks: 8/8 completed. Greedy. Quality = interim structural+marker PROXY (not compile-rate/Pass@1).

| Task | ptok | TTFT s | tok/s | total s | struct | mk +/- | score |
|---|---|---|---|---|---|---|---|
| pick_place | 3609 | 1.717 | 67.8 | 7.38 | x | 13/0 | 40 |
| approach_grasp | 4025 | 1.276 | 66.4 | 6.08 | OK | 10/0 | 100 |
| movej_movel | 3990 | 1.39 | 63.5 | 7.44 | x | 1/0 | 5 |
| io_pulse | 3144 | 1.068 | 61.1 | 2.82 | OK | 7/0 | 95 |
| init_home | 3630 | 1.298 | 60.1 | 4.03 | x | 7/0 | 35 |
| above_pick_down | 4514 | 1.693 | 56.3 | 7.27 | OK | 13/0 | 100 |
| palletize | 3050 | 1.044 | 61.6 | 7.27 | x | 8/3 | 10 |
| home_init_tool | 3706 | 1.409 | 53.9 | 8.53 | x | 14/0 | 40 |

## Summary
- Mean TTFT: **1.36 s**
- Mean decode: **61.34 tok/s**
- Mean end-to-end: **6.35 s**
- Structural validity: **38%** of tasks
- **Mean quality score: 53.12/100** (interim proxy)
