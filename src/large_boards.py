"""Challenge 5 - DQN vs tabular Q-Learning on larger boards (deterministic core game, spec reward)."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from paths import RESULTS
from sl_env import Recorder, SnakesLaddersEnv, bfs_min_moves, R_LADDER, R_NORMAL, R_SNAKE
import run_experiments as rx

def cycle(n, snakes, ladders):
    """vectorised positive-reward-cycle test (Bellman-Ford)"""
    src, dst, w = [], [], []
    for s in range(1, n):
        for d in range(1, 7):
            t = s + d
            if t >= n: continue
            src.append(s); w.append(R_LADDER if t in ladders else R_SNAKE if t in snakes else R_NORMAL)
            dst.append(ladders.get(t, snakes.get(t, t)))
    src, dst, w = map(np.array, (src, dst, w)); best = np.zeros(n + 1)
    for _ in range(n + 2):
        new = best.copy(); np.maximum.at(new, dst, best[src] + w)
        if np.allclose(new, best): return False
        best = new
    return True


def make_large(n, sn, ld, seed, min_opt):
    """Build incrementally, keeping each snake/ladder only if the board stays free of reward cycles."""
    rng = np.random.default_rng(seed); gap = max(3, n // 10)
    while True:
        used, snakes, ladders = {1, n}, {}, {}
        kinds = ["L"] * ld + ["S"] * sn; rng.shuffle(kinds); fails = 0
        for k in kinds:
            for _ in range(200):
                a, b = sorted(map(int, rng.choice(np.arange(2, n), 2, replace=False)))
                if not gap <= b - a <= n // 3 or a in used or b in used: continue
                (ladders if k == "L" else snakes).__setitem__(*((a, b) if k == "L" else (b, a)))
                if cycle(n, snakes, ladders):
                    (ladders if k == "L" else snakes).pop(a if k == "L" else b)
                    continue
                used |= {a, b}; break
        opt = bfs_min_moves(n, {**snakes, **ladders})
        if len(snakes) == sn and len(ladders) == ld and opt and opt >= min_opt:
            return {"n": n, "snakes": snakes, "ladders": ladders}


SPECS = {  # n, snakes, ladders, min_opt, max_steps, tabular episodes, dqn steps
    "N=100": (100, 8, 8, 12, 300, 15_000, 200_000),
    "N=200": (200, 16, 16, 16, 600, 40_000, 400_000),
    "N=400": (400, 32, 32, 20, 1200, 80_000, 800_000),
}


def job(a):
    name, algo, seed = a
    n, sn, ld, mo, ms, eps, steps = SPECS[name]
    b = make_large(n, sn, ld, 7, mo); t0 = time.time()
    if algo == "QLearning": env, ev, _ = rx.tabular("QLearning", b, ms, eps, seed)
    else: env, ev = rx.sb3_train("DQN", b, ms, steps, seed)
    opt = bfs_min_moves(n, {**b["snakes"], **b["ladders"]})
    L = np.convolve(env.lengths, np.ones(100) / 100, "valid"); i = np.flatnonzero(L <= 1.25 * opt)
    r = dict(name=name, algo=algo, seed=seed, opt=opt, secs=time.time() - t0, episodes=len(env.lengths),
             conv_episode=int(i[0] + 100) if len(i) else None, **ev)
    print(r, flush=True); return r


if __name__ == "__main__":
    jobs = [(n, a, s) for n in SPECS for a in ("DQN", "QLearning") for s in range(2)]
    jobs.sort(key=lambda j: j[1] != "DQN")
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, jobs))
    json.dump(res, open(RESULTS / "large_boards.json", "w"), indent=1)
