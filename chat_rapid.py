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
    from local.index_retriever import HybridFromIndex

    SYSTEM = (
        "You are a friendly, knowledgeable assistant specialised in ABB RAPID "
        "robot programming. Have a natural conversation: answer questions, explain "
        "concepts, and chat normally. When the user asks for robot code, write "
        "correct ABB RAPID — normally a complete MODULE with PROC main() unless "
        "they ask for something else. Reply in the same language the user writes "
        "in. Use the provided reference context when it is relevant; if a detail "
        "isn't supported by it, say so or leave a RAPID TODO comment instead of "
        "inventing syntax.")
    print(f"{DIM}[rag] loading index {DB_DIR} ...{RESET}", flush=True)
    retriever = HybridFromIndex(db_dir=DB_DIR, embedding_model=DEFAULT_EMBEDDING_MODEL)
    client = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key="sk-noop")

    QUIT = {":q", ":quit", ":exit", "quit", "exit", ":bye", "退出", "退出。"}
    W = 64
    print()
    print(f"{CYAN}{BOLD}╭{'─'*W}╮{RESET}")
    print(f"{CYAN}{BOLD}│{' Offline RAPID assistant  ·  '+os.path.basename(model):<{W}}│{RESET}")
    print(f"{CYAN}{BOLD}│{'  chat normally or ask for RAPID code':<{W}}│{RESET}")
    print(f"{CYAN}{BOLD}│{'  :quit exit · :reset clear · :sources evidence · :help':<{W}}│{RESET}")
    print(f"{CYAN}{BOLD}╰{'─'*W}╯{RESET}\n")

    history = []          # [{role, content}, ...] running conversation
    last_retrieved = []
    show_sources = False
    MAX_TURNS = 6         # keep recent history so it fits the context window

    def retrieve_ctx(msg):
        try:
            hits = retriever.retrieve(msg, top_k=6, candidate_k=18,
                                      language="en", fallback_language="en")
        except Exception:
            return "", []
        blocks = []
        for h in hits[:6]:
            m = h.get("metadata") or {}
            blocks.append(f"[{m.get('title')} · {m.get('section')}]\n"
                          f"{(h.get('document') or '')[:600]}")
        return "\n\n".join(blocks), hits

    while True:
        sys.stdout.write(f"{GREEN}{BOLD}You ›{RESET} ")
        sys.stdout.flush()
        try:
            msg = input().strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue
        low = msg.lower()
        if low in QUIT:
            break
        if low in (":reset", ":clear"):
            history.clear()
            print(f"{DIM}[conversation cleared]{RESET}\n")
            continue
        if low == ":sources":
            show_sources = not show_sources
            print(f"{DIM}[evidence display: {'on' if show_sources else 'off'}]{RESET}\n")
            continue
        if low in (":help", "?"):
            print(f"{DIM}Just talk to me. Ask for RAPID code and I'll write it. "
                  f"Commands: :quit  :reset  :sources  :help{RESET}\n")
            continue

        ctx, last_retrieved = retrieve_ctx(msg)
        call = [{"role": "system", "content": SYSTEM}]
        if ctx:
            call.append({"role": "system",
                         "content": f"Reference context (ABB RAPID manuals):\n{ctx}"})
        call += history[-2 * MAX_TURNS:]
        call.append({"role": "user", "content": msg})

        print(f"\n{CYAN}{BOLD}🤖 ›{RESET} ", end="", flush=True)
        reply = ""
        sys.stdout.write(YELLOW)
        try:
            stream = client.chat.completions.create(
                model="rapid-local", temperature=0.3, stream=True, messages=call)
            for chunk in stream:
                d = chunk.choices[0].delta.content if chunk.choices else None
                if d:
                    reply += d
                    sys.stdout.write(d)
                    sys.stdout.flush()
        except KeyboardInterrupt:
            sys.stdout.write(f"{RESET}\n{DIM}[reply interrupted]{RESET}")
        except Exception as e:
            sys.stdout.write(f"{RESET}\n{DIM}[error] {e}{RESET}")
        finally:
            sys.stdout.write(RESET)
        print("\n")

        if reply.strip():
            history.append({"role": "user", "content": msg})
            history.append({"role": "assistant", "content": reply})

        if show_sources and last_retrieved:
            print(f"{GREY}evidence:")
            for i, it in enumerate(last_retrieved[:6], 1):
                m = it.get("metadata") or {}
                print(f"  {i}. {m.get('title')} | {m.get('section')} | {m.get('file')}")
            print(RESET)

    stop()
    print(f"{DIM}[bye] server stopped.{RESET}")


if __name__ == "__main__":
    main()
