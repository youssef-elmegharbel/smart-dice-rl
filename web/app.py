"""Web interface for this project.

    python web/app.py            (then the browser opens at http://127.0.0.1:8767)

Reads this repository's results and runs its code live. Nothing outside web/ is written.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

sys.dont_write_bytecode = True          # no __pycache__ next to the project's code
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NEEDED = ["numpy", "gymnasium"]


def can_import(python, mods):
    try:
        return subprocess.run([python, "-c", "import " + ",".join(mods)], capture_output=True, timeout=90).returncode == 0
    except Exception:
        return False


def pick_python():
    """If this interpreter lacks packages, look for a Jupyter kernel or project venv that has them and restart in it."""
    import importlib.util
    missing = [m for m in NEEDED if importlib.util.find_spec(m) is None]
    if not missing or os.environ.get("WEBDEMO_PICKED"):
        return
    candidates = []
    for base in [os.environ.get("APPDATA"), Path.home() / ".local/share", os.environ.get("PROGRAMDATA")]:
        if base:
            for spec in glob.glob(str(Path(base) / "jupyter" / "kernels" / "*" / "kernel.json")):
                try:
                    candidates.append(json.loads(Path(spec).read_text(encoding="utf-8"))["argv"][0])
                except Exception:
                    pass
    for p in [ROOT]:
        candidates += [str(p / ".venv/Scripts/python.exe"), str(p / ".venv/bin/python")]
    here_has_core = all(importlib.util.find_spec(m) for m in NEEDED)
    wanted = [] if here_has_core else [NEEDED]
    for mods in wanted:
        for c in candidates:
            if Path(c).is_file() and can_import(c, mods):
                print("Restarting with", c)
                os.environ["WEBDEMO_PICKED"] = "1"
                raise SystemExit(subprocess.call([c, str(Path(__file__).resolve()), *sys.argv[1:]]))


# ---------------------------------------------------------------- shared helpers
def read_csv(path):
    def num(v):
        try:
            f = float(v)
            return f if f == f else None
        except ValueError:
            return v
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite(o):
    """NaN is not valid JSON; some result files contain it."""
    if isinstance(o, float):
        return o if o == o and abs(o) != float("inf") else None
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    return o


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------------------------------------------------------------- Project 2
HACK = {"n": 50, "snakes": {33: 14, 36: 31, 43: 17, 30: 19, 44: 2},
        "ladders": {11: 20, 16: 23, 3: 10, 22: 32, 13: 18}}      # same board as src/reward_shaping.py


def p2_mod():
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    import run_experiments
    import sl_env
    return sl_env, run_experiments


@lru_cache(maxsize=64)
def p2_board_obj(name, n, s, l, seed):
    env, _ = p2_mod()
    if name == "Hack_N50":
        return HACK, 150
    if name == "Custom":
        cap = max(1, n // 8)
        return env.make_board(n, min(s, cap), min(l, cap), seed, 0), 3 * n
    return env.build(name)


def p2_key(q):
    name = q.get("name", "Exp1_N30")
    if name not in ("Exp1_N30", "Exp2_N50", "Exp3_N100", "Hack_N50", "Custom"):
        raise ValueError("unknown board")
    if name != "Custom":
        return name, 0, 0, 0, 0
    return (name, clamp(int(q.get("n", 40)), 20, 100), clamp(int(q.get("snakes", 3)), 1, 12),
            clamp(int(q.get("ladders", 3)), 1, 12), clamp(int(q.get("seed", 1)), 0, 999))


def value_iteration(env_mod, board, max_steps, gamma=0.99):
    import numpy as np
    n = board["n"]
    env = env_mod.SnakesLaddersEnv(board, max_steps)
    S2, R, TE = np.zeros((n + 1, 6), int), np.zeros((n + 1, 6)), np.ones((n + 1, 6))
    for s in range(1, n):
        for a in range(6):
            env.pos, env.t = s, 0
            o2, r, te, _, _ = env.step(a)
            S2[s, a], R[s, a], TE[s, a] = o2 + 1, r, float(te)
    V = np.zeros(n + 1)
    for _ in range(20_000):
        Vn = (R + gamma * (1 - TE) * V[S2]).max(1)
        Vn[0] = Vn[n] = 0
        done = np.abs(Vn - V).max() < 1e-10
        V = Vn
        if done:
            break
    return (R + gamma * (1 - TE) * V[S2]).argmax(1)


def bfs_actions(env_mod, board):
    n, jumps = board["n"], {**board["snakes"], **board["ladders"]}
    dist = env_mod.bfs_policy(n, jumps)
    act = [0] * (n + 1)
    for s in range(1, n):
        act[s] = min((dist[jumps.get(s + d, s + d)], d - 1) for d in range(1, 7) if s + d <= n)[1]
    return act


def p2_board(q):
    import numpy as np
    env, _ = p2_mod()
    board, cap = p2_board_obj(*p2_key(q))
    rseed = clamp(int(q.get("rseed", 0)), 0, 10**6)
    return {"n": board["n"], "snakes": board["snakes"], "ladders": board["ladders"], "cap": cap,
            "opt": env.bfs_min_moves(board["n"], {**board["snakes"], **board["ladders"]}),
            "bfs": bfs_actions(env, board), "vi": value_iteration(env, board, cap).tolist(),
            "random": np.random.default_rng(rseed).integers(0, 6, size=cap + 1).tolist()}


def p2_train(q):
    import numpy as np
    _, runs = p2_mod()
    board, cap = p2_board_obj(*p2_key(q))
    episodes = clamp(int(q.get("episodes", 3000)), 50, 20000)
    algo = "SARSA" if q.get("algo") == "SARSA" else "QLearning"
    t0 = time.time()
    env, ev, Q = runs.tabular(algo, board, cap, episodes, clamp(int(q.get("tseed", 0)), 0, 999))
    chunks = np.array_split(np.asarray(env.lengths, float), min(160, episodes))
    ends = np.cumsum([len(c) for c in chunks])
    return {"actions": [0] + Q.argmax(1).tolist(), "secs": time.time() - t0, "algo": algo, "episodes": episodes,
            "curve": [[int(e), float(c.mean())] for e, c in zip(ends, chunks)], **ev}


@lru_cache(maxsize=1)
def p2_runs():
    out = {}
    for f in sorted((ROOT / "results" / "runs").glob("*.json")):
        r = read_json(f)
        out.setdefault((r["cfg"], r["algo"]), []).append(r)
    return out


def p2_curves(q):
    import numpy as np
    env, _ = p2_mod()
    cfg = q.get("cfg", "Exp2_N50")
    key = q.get("key", "lengths")
    if cfg not in env.CONFIGS or key not in ("lengths", "returns", "successes"):
        raise ValueError("bad curve request")
    win = clamp(int(q.get("win", 100)), 1, 500)
    logx = q.get("logx", "1") == "1"
    series = {}
    for (c, algo), runs in p2_runs().items():
        if c != cfg:
            continue
        L = min(len(r[key]) for r in runs)
        w = min(win, L)
        stack = []
        for r in runs:
            cs = np.cumsum(np.insert(np.asarray(r[key][:L], float), 0, 0))
            stack.append((cs[w:] - cs[:-w]) / w)
        stack = np.stack(stack)
        x = np.arange(stack.shape[1]) + w
        pick = (np.unique(np.geomspace(1, len(x), 220).astype(int)) - 1) if logx else \
            np.unique(np.linspace(0, len(x) - 1, 220).astype(int))
        series[algo] = {"x": x[pick].tolist(), "y": stack.mean(0)[pick].round(3).tolist(),
                        "sd": stack.std(0)[pick].round(3).tolist()}
    board, _ = env.build(cfg)
    return {"series": series, "opt": env.bfs_min_moves(board["n"], {**board["snakes"], **board["ladders"]})}


def p2_results():
    r = ROOT / "results"
    rs = read_json(r / "reward_shaping.json")
    rd = read_json(r / "random_dice.json")
    for row in rd:                                    # drop the long per-episode arrays
        row["algos"] = {k: {"turns": sum(x["turns"] for x in v) / len(v), "win": sum(x["win"] for x in v) / len(v),
                            "agree": sum(x["policy_agreement"] for x in v) / len(v)} for k, v in row["algos"].items()}
    db = read_json(r / "dynamic_board.json")
    db.pop("adaptation", None)
    db.pop("adaptation_opt", None)
    figs = [p.name for p in sorted((ROOT / "figures").glob("*.png"))]
    return {"summary": read_csv(r / "summary.csv"), "random_dice": rd,
            "shield": read_json(r / "special_action.json"), "dynamic": db,
            "multiplayer": read_json(r / "multiplayer.json"), "large": read_json(r / "large_boards.json"),
            "shaping": rs, "figures": figs}


API = {"board": p2_board, "train": p2_train, "curves": p2_curves, "results": lambda q: p2_results()}
FIGURES = ROOT / "figures"


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".woff2": "font/woff2"}

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE / "static"), **kw)

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        path = unquote(url.path).lstrip("/")
        if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
            return self.send(403, b"forbidden", "text/plain")
        if path.startswith("api/"):
            try:
                fn = API[path[4:]]
                data = fn({k: v[0] for k, v in parse_qs(url.query).items()})
                return self.send(200, json.dumps(finite(data), allow_nan=False).encode(), "application/json")
            except Exception as e:
                print(f"error in /{path}: {type(e).__name__}: {e}")
                return self.send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")
        if path.startswith("fig/"):
            base = FIGURES
            f = (base / path[4:]).resolve()
            if f.suffix != ".png" or base.resolve() not in f.parents or not f.is_file():
                return self.send(404, b"not found", "text/plain")
            return self.send(200, f.read_bytes(), "image/png")
        return super().do_GET()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    pick_python()
    import importlib.util
    missing = [m for m in NEEDED if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit(f"Missing packages: {', '.join(missing)}\nInstall with:  pip install {' '.join(missing)}")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print("Serving", url, "(Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
