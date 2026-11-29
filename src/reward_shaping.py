"""Challenge 6 - reward shaping. Q-Learning on the deterministic core game with different reward functions.
Learning uses the *shaped* reward; every metric is computed on the TRUE game (moves, success) so
shaping that hurts the real objective is visible. Also includes the reward-hacking board."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import FIGURES, RESULTS
from sl_env import CONFIGS, SnakesLaddersEnv, build, bfs_min_moves, R_GOAL, R_LADDER, R_SNAKE

GAMMA = 0.99
HACK = {"n": 50, "snakes": {33: 14, 36: 31, 43: 17, 30: 19, 44: 2}, "ladders": {11: 20, 16: 23, 3: 10, 22: 32, 13: 18}}
phi = lambda s, n, done: 0.0 if done else 50.0 * s / n

VARIANTS = {
    "spec (+100/+20/-1/-20/-10)": lambda r, s, s2, n, d: r,
    "sparse (goal only)": lambda r, s, s2, n, d: 100.0 if d else 0.0,
    "step-penalty only": lambda r, s, s2, n, d: 100.0 if d else -1.0,
    "spec + potential shaping": lambda r, s, s2, n, d: r + GAMMA * phi(s2, n, d) - phi(s, n, False),
    "spec + naive progress bonus": lambda r, s, s2, n, d: r + 0.5 * max(0, s2 - s),  # paid on every forward gain, ladders included
    "big ladder (+50)": lambda r, s, s2, n, d: 50.0 if r == R_LADDER else r,
}


def run(board, ms, variant, episodes, seed):
    f = VARIANTS[variant]; rng = np.random.default_rng(seed); n = board["n"]
    env = SnakesLaddersEnv(board, ms); Q = np.zeros((n + 1, 6)); lens = []
    decay = int(.6 * episodes)
    pick = lambda s, e: int(rng.integers(6)) if rng.random() < e else int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
    for ep in range(episodes):
        e = max(.05, 1 - .95 * ep / decay); env.reset(); s = 1; done = False; L = 0
        while not done:
            a = pick(s, e); o2, r, te, tr, _ = env.step(a); s2 = o2 + 1
            rs = f(r, s, s2, n, te)
            Q[s, a] += .1 * (rs + (0 if te else GAMMA * Q[s2].max()) - Q[s, a]); s = s2; done = te or tr; L += 1
        lens.append(L)
    env.reset(); s = 1; done = False; L = 0
    while not done:
        o, r, te, tr, _ = env.step(int(np.argmax(Q[s]))); s = o + 1; done = te or tr; L += 1
    return lens, bool(te), L


def conv(lens, opt, w=100):
    c = np.cumsum(np.insert(np.asarray(lens, float), 0, 0)); m = (c[w:] - c[:-w]) / w
    i = np.flatnonzero(m <= 1.25 * opt); return int(i[0] + w) if len(i) else np.nan


if __name__ == "__main__":
    boards = {c: (*build(c), CONFIGS[c]["episodes"]) for c in CONFIGS}
    boards["Hack_N50 (reward cycle)"] = (HACK, 150, 6000)
    rows = []; curves = {}
    for bn, (b, ms, eps) in boards.items():
        opt = bfs_min_moves(b["n"], {**b["snakes"], **b["ladders"]})
        for v in VARIANTS:
            res = [run(b, ms, v, eps, s) for s in range(5)]
            ok = [r[1] for r in res]; mv = [r[2] for r in res]
            cs = [conv(r[0], opt) for r in res]
            rows.append(dict(board=bn, variant=v, bfs=opt, solved=f"{sum(ok)}/5",
                             optimal=f"{sum(o and m == opt for o, m in zip(ok, mv))}/5",
                             eval_moves=float(np.mean([m if o else ms for o, m in zip(ok, mv)])),
                             conv_eps=float(np.nanmean(cs)) if not np.all(np.isnan(cs)) else float("nan"),
                             never_converged=int(np.isnan(cs).sum())))
            curves[(bn, v)] = np.mean([np.convolve(r[0], np.ones(100) / 100, "valid") for r in res], 0)
            print(rows[-1], flush=True)
    json.dump(rows, open(RESULTS / "reward_shaping.json", "w"), indent=1)
    fig, axs = plt.subplots(1, 4, figsize=(22, 4.5))
    for ax, bn in zip(axs, boards):
        for v in VARIANTS:
            ax.plot(np.arange(len(curves[(bn, v)])) + 100, curves[(bn, v)], label=v)
        ax.set_yscale("log"); ax.set_xscale("log"); ax.set_title(bn); ax.set_xlabel("episode"); ax.set_ylabel("true moves/episode (rolling 100)"); ax.grid(alpha=.3)
    axs[0].legend(fontsize=7); plt.tight_layout(); os.makedirs(FIGURES, exist_ok=True); plt.savefig(FIGURES / "reward_shaping.png", dpi=130)
