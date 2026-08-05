# Thor benchmark — qwen25coder14b-Q4_K_M.gguf

Tasks: 8/8 completed. Greedy. Quality = interim structural+marker PROXY (not compile-rate/Pass@1).

| Task | ptok | TTFT s | tok/s | total s | struct | mk +/- | score |
|---|---|---|---|---|---|---|---|
| pick_place | 3609 | 2.837 | 35.7 | 8.69 | OK | 15/0 | 100 |
| approach_grasp | 4025 | 2.923 | 34.5 | 9.27 | OK | 9/0 | 100 |
| movej_movel | 3990 | 2.901 | 34.3 | 5.27 | OK | 9/0 | 100 |
| io_pulse | 3144 | 2.316 | 34.9 | 4.32 | OK | 6/0 | 90 |
| init_home | 3630 | 2.546 | 35.4 | 5.34 | OK | 7/0 | 95 |
| above_pick_down | 4514 | 3.196 | 34.2 | 11.46 | OK | 9/0 | 100 |
| palletize | 3050 | 2.394 | 32.8 | 13.74 | OK | 8/0 | 100 |
| home_init_tool | 3706 | 3.085 | 30.9 | 6.84 | x | 7/0 | 35 |

## Summary
- Mean TTFT: **2.77 s**
- Mean decode: **34.09 tok/s**
- Mean end-to-end: **8.12 s**
- Structural validity: **88%** of tasks
- **Mean quality score: 90/100** (interim proxy)
