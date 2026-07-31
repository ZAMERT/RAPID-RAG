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
EMBED_PORT = 8081
EMBED_URL = f"http://{HOST}:{EMBED_PORT}/v1/embeddings"

# ---- colors (degrade to plain text if not a TTY) ----
_TTY = sys.stdout.isatty()
def _c(code): return code if _TTY else ""
RESET, BOLD, DIM = _c("\033[0m"), _c("\033[1m"), _c("\033[2m")
CYAN, GREEN, YELLOW, GREY = _c("\033[36m"), _c("\033[32m"), _c("\033[33m"), _c("\033[90m")


def find_model(explicit):
    if explicit:
        return explicit
    env = os.environ.get("CHAT_MODEL")
    if env and os.path.isfile(env):
        return env
    # search common locations (this folder, then Thor's ~/capstone and home)
    for pat in ("models/*.gguf",
                os.path.expanduser("~/capstone/*.gguf"),
                os.path.expanduser("~/*.gguf")):
        cands = [p for p in sorted(glob.glob(pat))
                 if "mmproj" not in os.path.basename(p).lower()
                 and "bge" not in os.path.basename(p).lower()]   # skip the embedder GGUF
        if cands:
            return cands[0]
    sys.exit("No .gguf model found. Pass --model /path/to/model.gguf "
             "(or set CHAT_MODEL, or put a .gguf in ./models/).")


def find_server(explicit):
    if explicit and os.path.isfile(explicit):
        return explicit
    env = os.environ.get("LLAMA_SERVER")
    if env and os.path.isfile(env):
        return env
    for p in ("bin/llama-server",
              os.path.expanduser("~/llama.cpp/build/bin/llama-server"),
              "/usr/local/bin/llama-server", "/usr/bin/llama-server"):
        if os.path.isfile(p):
            return p
    sys.exit("llama-server not found. Pass --llama-server /path/to/llama-server "
             "(or set LLAMA_SERVER).")


def ensure_index():
    if os.path.isdir(DB_DIR):
        return
    print(f"{DIM}[setup] first run: building demo corpus + index (one-time)...{RESET}", flush=True)
    subprocess.run([sys.executable, "local/build_demo_corpus.py"], check=True)
    subprocess.run([sys.executable, "build_rapid_index_segmented.py", "--db-dir", DB_DIR], check=True)


def find_embed_model(explicit=None):
    if explicit and os.path.isfile(explicit):
        return explicit
    env = os.environ.get("EMBED_GGUF")
    if env and os.path.isfile(env):
        return env
    for pat in ("models/bge-m3*.gguf", "models/*bge*.gguf", "*bge*.gguf",
                os.path.expanduser("~/capstone/*bge*.gguf")):
        c = sorted(glob.glob(pat))
        if c:
            return c[0]
    sys.exit("bge-m3 GGUF not found. Put bge-m3-f16.gguf in ./models/ "
             "(or set EMBED_GGUF).")


def _launch(cmd, log_path, label, port):
    """Start a llama-server, wait for /health, return a stop() fn."""
    log = open(log_path, "w")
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

    sys.stdout.write(f"{DIM}[{label}] loading ")
    sys.stdout.flush()
    url = f"http://{HOST}:{port}/health"
    for _ in range(240):
        if proc.poll() is not None:
            sys.exit(f"\n{label} server exited early — see {os.path.basename(log_path)}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    print(f"ready{RESET}"); return stop
        except Exception:
            sys.stdout.write("."); sys.stdout.flush()
        time.sleep(1)
    sys.exit(f"\n{label} server did not become ready — see {os.path.basename(log_path)}")


def start_server(model, server_bin, ngl="99"):
    if not os.path.isfile(server_bin):
        sys.exit(f"llama-server not found: {server_bin}")
    cmd = [server_bin, "-m", model, "--host", HOST, "--port", str(PORT),
           "--alias", "rapid-local", "-c", "8192", "-ngl", str(ngl), "--temp", "0",
           # thinking support: use the model's own chat template (--jinja) and split
           # any <think> reasoning into a separate `reasoning_content` field. Harmless
           # for non-thinking models (they simply emit no reasoning_content).
           "--jinja", "--reasoning", "auto", "--reasoning-format", "deepseek"]
    return _launch(cmd, os.path.join(HERE, ".chat_server.log"), "llm", PORT)


def start_embed_server(embed_gguf, server_bin, ngl="99"):
    cmd = [server_bin, "-m", embed_gguf, "--embedding", "--pooling", "cls",
           "--host", HOST, "--port", str(EMBED_PORT), "-ngl", str(ngl)]
    return _launch(cmd, os.path.join(HERE, ".embed_server.log"), "embed", EMBED_PORT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--llama-server", default=None)
    ap.add_argument("--embed-model", default=None, help="bge-m3 GGUF (default: models/bge-m3-f16.gguf)")
    ap.add_argument("--ngl", default=os.environ.get("NGL", "99"),
                    help="GPU layers for the LLM (use 0 if CUDA is unavailable)")
    ap.add_argument("--embed-ngl", default=os.environ.get("EMBED_NGL", "99"),
                    help="GPU layers for the embedder")
    ap.add_argument("--temp", type=float, default=float(os.environ.get("TEMP", "0.2")),
                    help="sampling temperature; 0 = most deterministic/correct, "
                         "higher = more varied (default 0.2)")
    ap.add_argument("--hide-think", action="store_true",
                    default=os.environ.get("HIDE_THINK", "") not in ("", "0", "false"),
                    help="for thinking models: hide the reasoning, show only the final "
                         "answer (default: show reasoning dimmed). Non-thinking models "
                         "are unaffected.")
    args = ap.parse_args()

    model = find_model(args.model)
    server_bin = find_server(args.llama_server)
    embed_gguf = find_embed_model(args.embed_model)
    print(f"{DIM}[model]  {model}\n[embed]  {embed_gguf}\n[server] {server_bin}{RESET}")
    ensure_index()
    stop_llm = start_server(model, server_bin, args.ngl)
    stop_emb = start_embed_server(embed_gguf, server_bin, args.embed_ngl)

    def stop():
        stop_emb(); stop_llm()

    os.environ["OPENAI_BASE_URL"] = f"http://{HOST}:{PORT}/v1"
    os.environ.setdefault("OPENAI_API_KEY", "sk-noop")
    from openai import OpenAI
    from local.index_retriever import HybridFromIndex

    SYSTEM = (
        "You are a friendly, knowledgeable assistant specialised in ABB RAPID "
        "robot programming. Have a natural conversation: answer questions, explain "
        "concepts, and chat normally. When the user asks for robot code, write "
        "correct ABB RAPID and reply in the user's language. Use the provided "
        "reference context when it is relevant; if a value or instruction isn't "
        "given by the user or supported by the context, leave a RAPID TODO "
        "comment instead of inventing it.\n"
        "STRICT ABB RAPID SYNTAX RULES — never violate:\n"
        "1. Comments start with ! (exclamation). NEVER use // or /* */.\n"
        "2. Procedures are declared at MODULE level as siblings. NEVER nest a "
        "PROC inside PROC main() or inside another PROC — RAPID forbids it. "
        "Put helper procedures AFTER main's ENDPROC, still inside the MODULE, "
        "and CALL them from main.\n"
        "3. Declare all data (VAR/CONST/PERS) at the top of the module or "
        "procedure, before any executable instruction — never between MoveL/"
        "MoveJ/Set/other statements.\n"
        "4. A robtarget literal is nested: "
        "[[x,y,z],[q1,q2,q3,q4],[cf1,cf4,cf6,cfx],[9E9,9E9,9E9,9E9,9E9,9E9]] — "
        "not a flat list of numbers.\n"
        "5. Return a complete 'MODULE <name> ... ENDMODULE' containing "
        "'PROC main() ... ENDPROC', unless the user asks for a different shape.\n"
        "PICK-AND-PLACE MOTION & COLLISION RULES:\n"
        "- To PICK: first MoveL to an approach point directly ABOVE the object "
        "(Offs(p,0,0,+approach)), then MoveL down to the object with fine and "
        "grip; then MoveL straight back UP to a safe transit height before "
        "travelling.\n"
        "- To PLACE: travel to the target at a transit height that CLEARS every "
        "obstacle. If the user gives an obstacle/box height H, the point above "
        "the target must be higher than H (use H plus a margin, e.g. H+50), not "
        "a small offset. Then MoveL DOWN into the place point with fine, "
        "release, then MoveL straight back UP above H.\n"
        "- Never travel horizontally at object level across an obstacle — always "
        "lift above it first. Retract offsets are POSITIVE Z (up), never "
        "negative into the surface.\n"
        "- Grip/release happen at fine stop points; use zone (e.g. z10/z50) only "
        "at via points.\n"
        "- Use EXACTLY the tool, work object, signals and routine names the user "
        "gives (e.g. tool onrobot_f, functions wi_g_Grip/wi_g_Release). Do not "
        "substitute tool0/wobj0 when the user named a specific one.\n"
        "Follow this STRUCTURE for pick-and-place (adapt positions/tools/heights "
        "to the user's actual data, do not copy these values):\n"
        "MODULE PickPlaceExample\n"
        "  CONST robtarget pPick := [[500,0,200],[0,0,1,0],[0,0,0,0],[9E9,9E9,9E9,9E9,9E9,9E9]];\n"
        "  CONST robtarget pDrop := [[300,200,150],[0,0,1,0],[0,0,0,0],[9E9,9E9,9E9,9E9,9E9,9E9]];\n"
        "  VAR num clear := 100;   ! transit height that clears obstacles (>= obstacle height)\n"
        "  PROC main()\n"
        "    PickPlace pPick, pDrop;\n"
        "  ENDPROC\n"
        "  PROC PickPlace(robtarget pFrom, robtarget pTo)\n"
        "    MoveL Offs(pFrom,0,0,clear), v200, z20, tGripper;   ! approach above\n"
        "    MoveL pFrom, v50, fine, tGripper;                   ! down to object\n"
        "    ! grip here\n"
        "    MoveL Offs(pFrom,0,0,clear), v200, z20, tGripper;   ! lift straight up\n"
        "    MoveL Offs(pTo,0,0,clear), v200, z20, tGripper;     ! travel above obstacle\n"
        "    MoveL pTo, v50, fine, tGripper;                     ! down to place\n"
        "    ! release here\n"
        "    MoveL Offs(pTo,0,0,clear), v200, z20, tGripper;     ! retract straight up\n"
        "  ENDPROC\n"
        "ENDMODULE")
    print(f"{DIM}[rag] loading index {DB_DIR} ...{RESET}", flush=True)
    retriever = HybridFromIndex(db_dir=DB_DIR, embed_url=EMBED_URL)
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

        reply = ""
        # thinking models stream `reasoning_content` (the <think> block) before the
        # actual `content`. We show reasoning dimmed under a 🤔 header (unless
        # --hide-think), then the answer under 🤖. Only the answer is kept in history.
        think_open = False   # currently streaming reasoning
        answer_open = False  # answer header already printed
        try:
            stream = client.chat.completions.create(
                model="rapid-local", temperature=args.temp, stream=True, messages=call)
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                rc = getattr(delta, "reasoning_content", None)
                if rc and not args.hide_think:
                    if not think_open:
                        sys.stdout.write(f"\n{DIM}🤔 thinking…{RESET}\n{GREY}")
                        think_open = True
                    sys.stdout.write(rc)
                    sys.stdout.flush()
                c = delta.content
                if c:
                    if not answer_open:
                        if think_open:
                            sys.stdout.write(f"{RESET}\n")   # close the reasoning block
                        sys.stdout.write(f"\n{CYAN}{BOLD}🤖 ›{RESET} {YELLOW}")
                        answer_open = True
                    reply += c
                    sys.stdout.write(c)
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
