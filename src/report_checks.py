"""Evidence for the report questions (README "Report questions"). Runs in under a minute on CPU.
 1. Reward-optimal vs move-optimal: exact value iteration (gamma=0.99) on each core board, compared
    with BFS and with the greedy Q-Learning / SARSA paths of the core runs.
 2. Fewer episodes: Q-Learning with smaller episode budgets (epsilon still decays over 60% of the budget).
"""
import numpy as np

import run_experiments as rx
from sl_env import CONFIGS, SnakesLaddersEnv, bfs_min_moves, build

GAMMA = 0.99
FRACTIONS = [0.05, 0.1, 0.25, 0.5, 1.0]


def greedy_path(board, ms, act):
    env = SnakesLaddersEnv(board, ms); o, _ = env.reset()
    path, R, G, k, done = [1], 0.0, 0.0, 0, False
    while not done:
        o, r, te, tr, _ = env.step(act(o)); path.append(o + 1)
        R += r; G += GAMMA ** k * r; k += 1; done = te or tr
    return dict(moves=k, ret=R, disc=G, success=te, path=path)


def value_iteration(board, ms):
    n = board["n"]; Q = np.zeros((n, 6)); env = SnakesLaddersEnv(board, ms)
    while True:
        new = np.zeros_like(Q)
        for s in range(1, n):
            for a in range(6):
                env.pos, env.t = s, 0
                o2, r, te, _, _ = env.step(a)
                new[s - 1, a] = r + (0 if te else GAMMA * Q[o2].max())
        if np.abs(new - Q).max() < 1e-10:
            return new
        Q = new


def show(name, x):
    print(f"  {name:<22} moves {x['moves']:>3}  return {x['ret']:>6.0f}  discounted {x['disc']:>7.2f}  path {x['path']}")


if __name__ == "__main__":
    for c in CONFIGS:
        board, ms = build(c)
        print(f"\n=== {c}: BFS minimum {bfs_min_moves(board['n'], {**board['snakes'], **board['ladders']})} moves ===")
        Q = value_iteration(board, ms)
        show("value iteration", greedy_path(board, ms, lambda s: int(np.argmax(Q[s]))))
        for algo in ("QLearning", "SARSA"):
            for seed in rx.SEEDS:
                _, _, T = rx.tabular(algo, board, ms, CONFIGS[c]["episodes"], seed)
                show(f"{algo} seed {seed}", greedy_path(board, ms, lambda s: int(np.argmax(T[s]))))

    print("\n=== Q-Learning with fewer episodes (5 seeds) ===")
    for c in CONFIGS:
        board, ms = build(c)
        opt = bfs_min_moves(board["n"], {**board["snakes"], **board["ladders"]})
        for f in FRACTIONS:
            episodes = int(f * CONFIGS[c]["episodes"])
            evs = [rx.tabular("QLearning", board, ms, episodes, seed)[1] for seed in range(5)]
            print(f"  {c:<10} episodes {episodes:>6}: success {sum(e['eval_success'] == 1 for e in evs)}/5  "
                  f"optimal {sum(e['eval_success'] == 1 and e['eval_moves'] == opt for e in evs)}/5  "
                  f"mean moves {np.mean([e['eval_moves'] for e in evs]):.1f}")
