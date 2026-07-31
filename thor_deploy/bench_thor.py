#!/usr/bin/env python3
"""
Thor benchmark — measure the local model's SPEED and QUALITY on ABB RAPID tasks,
with an explicit scorecard. Self-managing: starts/stops the local llama-server,
retrieves from the shipped index (grounded), runs a fixed task set greedily.

    python3 bench_thor.py                 # auto-detect model/server like chat_rapid
    python3 bench_thor.py --model ~/capstone/qwen25coder14b-Q4_K_M.gguf

Metrics per task: prompt tokens, TTFT (s), decode tok/s, total (s);
Quality HEADLINE = structural validity (interim proxy, not compile-rate/Pass@1):
  - structure_ok : passes the RAPID structural validator (MODULE/PROC/ENDPROC, no fences/prose)
  - markers +/-  : raw idiom marker counts — ADVISORY ONLY. The marker-based
                   composite `score` is RETRACTED (report §3.2.5): markers do not
                   track correctness (a struct-FAIL task can out-score a struct-OK
                   one), so `score` is printed for backward-compat but MUST NOT be
                   used in any conclusion. Report structural validity instead.

Outputs: bench_results.csv + bench_results.md
"""
import argparse
import csv
import os
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

# reuse the exact model/server detection + server lifecycle from chat_rapid
from chat_rapid import (find_model, find_server, find_embed_model, start_server,
                        start_embed_server, DB_DIR, HOST, PORT, EMBED_URL)
from rapid_markers import POS_MARKERS, NEG_MARKERS, count

TASKS = [
    ("pick_place", "move from home to pPick, close doGripper, move to pPlace, open doGripper, return home"),
    ("approach_grasp", "approach 100 mm above pPick with a linear move, descend to pPick, close doGripper, then retract 100 mm"),
    ("movej_movel", "move joint-wise from home to p1, then move linearly to p2 stopping exactly (fine)"),
    ("io_pulse", "set doGripper to close, wait 0.3 seconds, then reset doGripper to open"),
    ("init_home", "initialize the robot with reduced acceleration and velocity, then move to a safe home position"),
    ("above_pick_down", "move the robot linearly to 200 mm above a pick point, then straight down to grasp, using MoveL and a defined tooldata"),
    ("palletize", "palletize 6 boxes in a 2x3 grid with 150 mm spacing using Offs from a bin origin"),
    ("home_init_tool", "write a homing routine that sets tooldata tGripper and moves to a safe home with MoveJ"),
]

SYSTEM = "You generate ABB RAPID code. Be precise and avoid hallucinating APIs."


def strip_fences(code):
    m = re.match(r"^```[A-Za-z0-9_+-]*\n(.*?)\n```$", code.strip(), re.S)
    if m:
        return m.group(1).strip()
    s = re.sub(r"^```[A-Za-z0-9_+-]*\n", "", code.strip())
    return re.sub(r"\n```$", "", s).strip()


def score(structure_ok, pos, neg):
    s = (60 if structure_ok else 0) + min(40, 5 * pos) - 10 * neg
    return max(0, min(100, s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--llama-server", default=None)
    ap.add_argument("--embed-model", default=None)
    ap.add_argument("--ngl", default=os.environ.get("NGL", "99"))
    ap.add_argument("--embed-ngl", default=os.environ.get("EMBED_NGL", "99"))
    ap.add_argument("--max-tokens", type=int, default=384)
    args = ap.parse_args()

    model = find_model(args.model)
    server_bin = find_server(args.llama_server)
    embed_gguf = find_embed_model(args.embed_model)
    print(f"[model]  {model}\n[embed]  {embed_gguf}\n[server] {server_bin}\n", flush=True)
    stop_llm = start_server(model, server_bin, args.ngl)
    stop_emb = start_embed_server(embed_gguf, server_bin, args.embed_ngl)

    def stop():
        stop_emb(); stop_llm()

    os.environ["OPENAI_BASE_URL"] = f"http://{HOST}:{PORT}/v1"
    os.environ.setdefault("OPENAI_API_KEY", "sk-noop")
    from openai import OpenAI
    from rapid_rag.prompts import rapid_generation_prompt
    from rapid_rag.validator import validate_rapid_code
    from local.index_retriever import HybridFromIndex

    print("[rag] loading index...", flush=True)
    retriever = HybridFromIndex(db_dir=DB_DIR, embed_url=EMBED_URL)
    client = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key="sk-noop")

    rows = []
    print(f"\nRunning {len(TASKS)} tasks (greedy)...\n", flush=True)
    for tid, task in TASKS:
        retrieved = retriever.retrieve(task, top_k=8, candidate_k=18,
                                       language="en", fallback_language="en")
        prompt = rapid_generation_prompt(task, retrieved)
        t0 = time.perf_counter()
        ttft = None
        text = ""
        usage = None
        try:
            for ch in client.chat.completions.create(
                    model="rapid-local", temperature=0, stream=True,
                    stream_options={"include_usage": True},
                    max_tokens=args.max_tokens,
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": prompt}]):
                if ch.usage:
                    usage = ch.usage
                d = ch.choices[0].delta.content if ch.choices else None
                if d:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text += d
        except Exception as e:
            print(f"  {tid}: ERROR {str(e)[:80]}", flush=True)
            rows.append(dict(task=tid, error=str(e)[:120]))
            continue
        total = time.perf_counter() - t0
        ptok = getattr(usage, "prompt_tokens", None)
        ctok = getattr(usage, "completion_tokens", None) or len(text.split())
        tok_s = round(ctok / max(1e-6, total - (ttft or 0)), 1)
        code = strip_fences(text)
        val = validate_rapid_code(code, retrieved)
        pos, neg = count(POS_MARKERS, code), count(NEG_MARKERS, code)
        sc = score(val.ok, pos, neg)
        row = dict(task=tid, prompt_tokens=ptok, completion_tokens=ctok,
                   ttft_s=round(ttft or 0, 3), decode_tok_s=tok_s,
                   total_s=round(total, 2), structure_ok=val.ok,
                   issues=len(val.issues), marker_pos=pos, marker_neg=neg,
                   score=sc)
        rows.append(row)
        print(f"  {tid:16s} ptok {ptok} | TTFT {row['ttft_s']}s | {tok_s} tok/s | "
              f"{row['total_s']}s | struct {'OK' if val.ok else 'x'} | "
              f"mk {pos}/{neg} | score(adv,retracted) {sc}", flush=True)

    stop()

    ok = [r for r in rows if "score" in r]
    cols = ["task", "prompt_tokens", "completion_tokens", "ttft_s", "decode_tok_s",
            "total_s", "structure_ok", "issues", "marker_pos", "marker_neg", "score", "error"]
    with open("bench_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})

    def mean(k):
        return round(statistics.mean(r[k] for r in ok), 2) if ok else 0

    lines = [f"# Thor benchmark — {os.path.basename(model)}", "",
             f"Tasks: {len(ok)}/{len(TASKS)} completed. Greedy. HEADLINE metric = "
             "**structural validity** (interim proxy, not compile-rate/Pass@1). "
             "`mk`/`score` are marker-based and RETRACTED per §3.2.5 — advisory "
             "only, not for conclusions.", "",
             "| Task | ptok | TTFT s | tok/s | total s | **struct** | mk (adv.) | ~~score~~ |",
             "|---|---|---|---|---|---|---|---|"]
    for r in ok:
        lines.append(f"| {r['task']} | {r['prompt_tokens']} | {r['ttft_s']} | "
                     f"{r['decode_tok_s']} | {r['total_s']} | "
                     f"{'OK' if r['structure_ok'] else 'x'} | "
                     f"{r['marker_pos']}/{r['marker_neg']} | {r['score']} |")
    passrate = round(100 * sum(1 for r in ok if r['structure_ok']) / len(ok), 0) if ok else 0
    npass = sum(1 for r in ok if r['structure_ok'])
    lines += ["", "## Summary",
              f"- **Structural validity: {npass}/{len(ok)} = {passrate:.0f}%** "
              "of tasks  ← HEADLINE quality metric",
              f"- Mean TTFT: **{mean('ttft_s')} s**",
              f"- Mean decode: **{mean('decode_tok_s')} tok/s**",
              f"- Mean end-to-end: **{mean('total_s')} s**",
              f"- ~~Mean marker score: {mean('score')}/100~~ (RETRACTED §3.2.5 — "
              "marker-based, do NOT use in conclusions)", ""]
    open("bench_results.md", "w").write("\n".join(lines))
    print("\n" + "\n".join(lines[-8:]), flush=True)
    print("\nSaved: bench_results.csv, bench_results.md", flush=True)


if __name__ == "__main__":
    main()
