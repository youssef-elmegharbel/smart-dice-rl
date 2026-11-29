"""Aggregate results/runs/*.json -> plots, summary table and board figure."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import FIGURES, RESULTS, RUNS
from sl_env import CONFIGS, SnakesLaddersEnv, bfs_min_moves, build
import run_experiments as rx

ALGOS = rx.ALGOS
COL = dict(QLearning="tab:blue", SARSA="tab:orange", DQN="tab:green", PPO="tab:red", A2C="tab:purple")
os.makedirs(FIGURES, exist_ok=True)
W = 100  # rolling window (episodes)


def load():
    d = {}
    for f in glob.glob(str(RUNS / "*.json")):
        r = json.load(open(f)); d.setdefault((r["cfg"], r["algo"]), []).append(r)
    return d


def smooth(x, w=W):
    x = np.asarray(x, float)
    if len(x) < w: w = max(1, len(x))
    c = np.cumsum(np.insert(x, 0, 0)); out = (c[w:] - c[:-w]) / w
    return out  # out[i] = mean of episodes i..i+w-1  (index i+w-1 is the episode it ends at)


def mean_curve(runs, key):
    L = min(len(r[key]) for r in runs)
    s = np.stack([smooth(r[key][:L]) for r in runs]); return s.mean(0), s.std(0)


def converge_ep(runs, opt):
    """Convergence criterion: first episode where the rolling-100 mean moves/episode (training, with
    exploration) is within 25% of the BFS optimum. (Success rate is useless here: even a random
    agent finishes the game within the step cap, so speed is what separates policies.)"""
    out = []
    for r in runs:
        s = smooth(r["lengths"]); idx = np.flatnonzero(s <= 1.25 * opt)
        out.append(int(idx[0] + W) if len(idx) else np.nan)
    return np.nanmean(out) if not np.all(np.isnan(out)) else np.nan


def board_fig(cfg, board, ax):
    n = board["n"]; cols = 10 if n > 30 else 10
    ax.set_xlim(0, cols); rows = int(np.ceil(n / cols)); ax.set_ylim(0, rows); ax.set_aspect("equal"); ax.axis("off")
    def xy(s):
        r, c = divmod(s - 1, cols); c = c if r % 2 == 0 else cols - 1 - c; return c + .5, r + .5
    for s in range(1, n + 1):
        x, y = xy(s); ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc="#f4f4f4" if (s % 2) else "white", ec="gray", lw=.5))
        ax.text(x - .42, y + .3, str(s), fontsize=6 if n > 50 else 8)
    for a, b in board["ladders"].items():
        (x1, y1), (x2, y2) = xy(a), xy(b); ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="green", lw=2))
    for a, b in board["snakes"].items():
        (x1, y1), (x2, y2) = xy(a), xy(b); ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="red", lw=2, ls="--"))
    ax.set_title(f"{cfg}: N={n}, {len(board['snakes'])} snakes (red), {len(board['ladders'])} ladders (green)", fontsize=9)


def main():
    d = load()
    # board figures
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    for ax, c in zip(axs, CONFIGS):
        board_fig(c, build(c)[0], ax)
    plt.tight_layout(); plt.savefig(FIGURES / "boards.png", dpi=130); plt.close()

    rows = []
    for c in CONFIGS:
        b, ms = build(c); opt = bfs_min_moves(b["n"], {**b["snakes"], **b["ladders"]})
        for a in ALGOS:
            runs = d.get((c, a), [])
            if not runs: continue
            last = lambda k: np.mean([np.mean(r[k][-W:]) for r in runs])
            rows.append(dict(Config=c, Algorithm=a, BFS_optimal_moves=opt, Seeds=len(runs),
                             Train_episodes=int(np.mean([len(r["returns"]) for r in runs])),
                             Eval_success_pct=100 * np.mean([r["eval_success"] for r in runs]),
                             Eval_avg_moves=np.mean([r["eval_moves"] for r in runs]),
                             Eval_avg_return=np.mean([r["eval_return"] for r in runs]),
                             Last100_train_moves=last("lengths"), Last100_train_return=last("returns"),
                             Last100_train_success_pct=100 * last("successes"),
                             Episodes_to_converge=converge_ep(runs, opt),
                             Optimal_in_seeds=f"{sum(abs(r['eval_moves']-opt)<1e-9 and r['eval_success']==1 for r in runs)}/{len(runs)}",
                             Train_secs=np.mean([r["secs"] for r in runs])))
    df = pd.DataFrame(rows).round(2); df.to_csv(RESULTS / "summary.csv", index=False)
    print(df.to_string())

    for key, ylab, fn in [("returns", "Total reward per episode", "reward"), ("lengths", "Moves per episode", "moves"),
                          ("successes", "Success rate", "success")]:
        fig, axs = plt.subplots(1, 3, figsize=(18, 4.5))
        for ax, c in zip(axs, CONFIGS):
            for a in ALGOS:
                runs = d.get((c, a))
                if not runs: continue
                m, s = mean_curve(runs, key); x = np.arange(len(m)) + W
                ax.plot(x, m, label=a, color=COL[a]); ax.fill_between(x, m - s, m + s, color=COL[a], alpha=.15)
            if key == "lengths":
                b, _ = build(c); ax.axhline(bfs_min_moves(b["n"], {**b["snakes"], **b["ladders"]}), color="k", ls=":", label="BFS optimum")
                ax.set_yscale("log")
            ax.set_title(c); ax.set_xlabel("training episode (rolling mean of 100, mean±std over seeds)"); ax.set_ylabel(ylab); ax.set_xscale("log")
            ax.grid(alpha=.3)
        axs[0].legend(); plt.tight_layout(); plt.savefig(FIGURES / f"{fn}_vs_episodes.png", dpi=130); plt.close()

    # Q-Learning vs SARSA
    fig, axs = plt.subplots(3, 3, figsize=(18, 11))
    for j, c in enumerate(CONFIGS):
        for i, (key, lab) in enumerate([("returns", "reward"), ("lengths", "moves"), ("successes", "success rate")]):
            for a in ("QLearning", "SARSA"):
                runs = d.get((c, a))
                if not runs: continue
                m, s = mean_curve(runs, key); x = np.arange(len(m)) + W
                axs[i, j].plot(x, m, label=a, color=COL[a]); axs[i, j].fill_between(x, m - s, m + s, color=COL[a], alpha=.2)
            axs[i, j].set_title(f"{c} – {lab}"); axs[i, j].grid(alpha=.3)
    axs[0, 0].legend(); plt.tight_layout(); plt.savefig(FIGURES / "qlearning_vs_sarsa.png", dpi=130); plt.close()

    # Training cost vs episodes in env steps (sample efficiency)
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.5))
    for ax, c in zip(axs, CONFIGS):
        for a in ALGOS:
            runs = d.get((c, a))
            if not runs: continue
            r = runs[0]; steps = np.cumsum(r["lengths"]); s = smooth(r["successes"])
            ax.plot(steps[W - 1:], s, label=a, color=COL[a])
        ax.set_xscale("log"); ax.set_title(c + " (seed 0)"); ax.set_xlabel("environment steps"); ax.set_ylabel("success rate (rolling 100)"); ax.grid(alpha=.3)
    axs[0].legend(); plt.tight_layout(); plt.savefig(FIGURES / "success_vs_env_steps.png", dpi=130); plt.close()


if __name__ == "__main__":
    main()
