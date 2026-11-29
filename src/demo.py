"""Demonstration: random policy vs learned (Q-Learning) policy vs BFS optimum, plus reward-hacking case."""
import numpy as np
import run_experiments as rx
from sl_env import CONFIGS, SnakesLaddersEnv, bfs_min_moves

def play(board, ms, act, seed=0, log=False):
    env = SnakesLaddersEnv(board, ms); o, _ = env.reset(seed=seed); R = 0; path = [1]; done = False
    while not done:
        a = act(o); o, r, te, tr, _ = env.step(a); R += r; path.append(o + 1); done = te or tr
        if log: print(f"  roll {a+1:>1} -> square {o+1:>3}  reward {r:+.0f}")
    return R, len(path) - 1, te

for c in CONFIGS:
    board, ms = rx.build(c); n = board["n"]
    opt = bfs_min_moves(n, {**board["snakes"], **board["ladders"]})
    rng = np.random.default_rng(0)
    rand = [play(board, ms, lambda o: int(rng.integers(6)), seed=i)[1:] for i in range(200)]
    print(f"\n=== {c}  (BFS optimum = {opt} moves) ===")
    print(f"BEFORE training (random policy, 200 games): success {100*np.mean([x[1] for x in rand]):.0f}%, "
          f"avg moves {np.mean([x[0] for x in rand]):.1f} (cap {ms})")
    print("One random-policy game, move by move:")
    game_rng = np.random.default_rng(0)
    R, L, ok = play(board, ms, lambda o: int(game_rng.integers(6)), log=True)
    print(f"  -> success={ok}, moves={L}, return={R:.0f}")
    env, ev, Q = rx.tabular("QLearning", board, ms, CONFIGS[c]["episodes"], 0)
    print(f"AFTER training ({CONFIGS[c]['episodes']} Q-Learning episodes): greedy game:")
    R, L, ok = play(board, ms, lambda o: int(np.argmax(Q[o])), log=True)
    print(f"  -> success={ok}, moves={L}, return={R:.0f}")
