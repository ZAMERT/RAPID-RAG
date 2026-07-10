#!/usr/bin/env python3
"""
chat_rapid.py — offline RAPID chat in your terminal.

Run it and talk to your local model in a dialog view: you type a task, the AI
streams back ready-to-use ABB RAPID code, live, fully offline. It starts and
stops the local llama.cpp server for you.

    python chat_rapid.py                 # zero-config: models/*.gguf + bin/llama-server
    python chat_rapid.py --model models/other-Q4_K_M.gguf

Commands inside the chat:  :sources  toggle retrieved evidence,  :quit / Ctrl-D  exit.
"""
import argparse
import atexit
import glob
import os
import signal
import subprocess
import sys
import time
import urllib.request

try:
    import readline  # enables proper line editing (backspace, arrows, history)
except Exception:
    readline = None

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")   # quiet embedder load
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

DB_DIR = "rapid_chroma_db_segmented"
HOST, PORT = "127.0.0.1", 8080

# ---- colors (degrade to plain text if not a TTY) ----
_TTY = sys.stdout.isatty()
def _c(code): return code if _TTY else ""
RESET, BOLD, DIM = _c("\033[0m"), _c("\033[1m"), _c("\033[2m")
CYAN, GREEN, YELLOW, GREY = _c("\033[36m"), _c("\033[32m"), _c("\033[33m"), _c("\033[90m")


def find_model(explicit):
    if explicit:
        return explicit
    cands = [p for p in sorted(glob.glob("models/*.gguf")) if "mmproj" not in os.path.basename(p)]
    if not cands:
        sys.exit("No model found. Put a .gguf in ./models/ (or pass --model).")
    return cands[0]


def ensure_index():
    if os.path.isdir(DB_DIR):
        return
    print(f"{DIM}[setup] first run: building demo corpus + index (one-time)...{RESET}", flush=True)
    subprocess.run([sys.executable, "local/build_demo_corpus.py"], check=True)
    subprocess.run([sys.executable, "build_rapid_index_segmented.py", "--db-dir", DB_DIR], check=True)


def start_server(model, server_bin):
    if not os.path.isfile(server_bin):
        sys.exit(f"llama-server not found: {server_bin}")
    log = open(os.path.join(HERE, ".chat_server.log"), "w")
    cmd = [server_bin, "-m", model, "--host", HOST, "--port", str(PORT),
           "--alias", "rapid-local", "-c", "8192", "-ngl", "99", "--temp", "0"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            preexec_fn=os.setsid if os.name != "nt" else None)

    def stop():
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM); proc.wait(10)
            except Exception:
                try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception: pass
    atexit.register(stop)

    sys.stdout.write(f"{DIM}[llama] loading {os.path.basename(model)} ")
    sys.stdout.flush()
    url = f"http://{HOST}:{PORT}/health"
    for _ in range(180):
        if proc.poll() is not None:
            sys.exit("\nllama-server exited early — see .chat_server.log")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    print(f"ready{RESET}"); return stop
        except Exception:
            sys.stdout.write("."); sys.stdout.flush()
        time.sleep(1)
    sys.exit("\nllama-server did not become ready — see .chat_server.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--llama-server", default=os.path.join("bin", "llama-server"))
    args = ap.parse_args()

    model = find_model(args.model)
    ensure_index()
    stop = start_server(model, args.llama_server)

    os.environ["OPENAI_BASE_URL"] = f"http://{HOST}:{PORT}/v1"
    os.environ.setdefault("OPENAI_API_KEY", "sk-noop")
    from openai import OpenAI
    from rapid_rag.embeddings import DEFAULT_EMBEDDING_MODEL
    from rapid_rag.prompts import rapid_generation_prompt
    from local.index_retriever import HybridFromIndex

    SYSTEM = "You generate ABB RAPID code. Be precise and avoid hallucinating APIs."
    # Hybrid retrieval sourced entirely from the prebuilt index (vector + BM25),
    # so it works from a shipped rapid_chroma_db_segmented with no source HTML.
    print(f"{DIM}[rag] loading index {DB_DIR} ...{RESET}", flush=True)
    retriever = HybridFromIndex(db_dir=DB_DIR, embedding_model=DEFAULT_EMBEDDING_MODEL)
    client = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key="sk-noop")

    W = 64
    print()
    print(f"{CYAN}{BOLD}╭{'─'*W}╮{RESET}")
    print(f"{CYAN}{BOLD}│{' Offline RAPID assistant  ·  '+os.path.basename(model):<{W}}│{RESET}")
    print(f"{CYAN}{BOLD}│{'  type a task · :sources evidence · :quit exit':<{W}}│{RESET}")
    print(f"{CYAN}{BOLD}╰{'─'*W}╯{RESET}\n")

    show_sources = False
    while True:
        # Print the coloured label ourselves, then read with an EMPTY input()
        # prompt: raw ANSI codes inside input()'s prompt make readline miscount
        # the cursor position and break backspace/deletion.
        sys.stdout.write(f"{GREEN}{BOLD}You ›{RESET} ")
        sys.stdout.flush()
        try:
            task = input().strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not task:
            continue
        if task in (":q", ":quit", ":exit"):
            break
        if task == ":sources":
            show_sources = not show_sources
            print(f"{DIM}[evidence display: {'on' if show_sources else 'off'}]{RESET}\n")
            continue

        retrieved = retriever.retrieve(task, top_k=8, candidate_k=18,
                                       language="en", fallback_language="en")
        prompt = rapid_generation_prompt(task, retrieved)

        print(f"\n{CYAN}{BOLD}🤖 RAPID-AI ›{RESET}")
        try:
            stream = client.chat.completions.create(
                model="rapid-local", temperature=0, stream=True,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": prompt}])
            # line-buffered: print code lines live, silently drop ``` fence lines
            buf = ""
            for chunk in stream:
                d = chunk.choices[0].delta.content if chunk.choices else None
                if not d:
                    continue
                buf += d
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    if line.strip().startswith("```"):
                        continue
                    print(f"{YELLOW}{line}{RESET}", flush=True)
            if buf and not buf.strip().startswith("```"):
                print(f"{YELLOW}{buf}{RESET}", flush=True)
        except Exception as e:
            print(f"{DIM}[error] {e}{RESET}")

        if show_sources:
            print(f"\n{GREY}evidence:")
            for i, it in enumerate(retrieved[:6], 1):
                m = it.get("metadata") or {}
                print(f"  {i}. {m.get('title')} | {m.get('section')} | {m.get('file')}")
            print(RESET, end="")
        print()

    stop()
    print(f"{DIM}[bye] server stopped.{RESET}")


if __name__ == "__main__":
    main()
