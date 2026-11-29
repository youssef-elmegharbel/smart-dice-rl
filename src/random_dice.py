"""Challenge 1 - Random dice.

MDP revision: the dice value is NOT chosen by the agent, it is sampled by the environment.
The only decision left is the dice MODE (our design choice, documented in README):
    action 0: roll one die           -> d ~ Uniform{1..6}
    action 1: roll two dice, take the LOWER one -> P(d) = (13-2d)/36  (safer: fewer big jumps/overshoots)
Transitions are now stochastic: P(s'|s,a) = sum_d P(d|a) * [board rule applied to s+d].
Reference optimum: value iteration on the known model (maximum expected discounted return, gamma=0.99),
then exact expected game length under that policy (linear solve). RL never sees the model.
"""
import json, os, sys
import numpy as np

from paths import RESULTS
from sl_env import CONFIGS, SnakesLaddersEnv, build, R_GOAL, R_INVALID, R_LADDER, R_NORMAL, R_SNAKE

GAMMA = 0.99
DICE_P = np.array([[1 / 6] * 6, [(13 - 2 * d) / 36 for d in range(1, 7)]])  # [mode, d-1]


class RandomDiceEnv(SnakesLaddersEnv):
    def __init__(self, board, max_steps=200):
        super().__init__(board, max_steps)
        self.action_space = type(self.action_space)(2)

    def step(self, action):
        d = int(self.np_random.choice(6, p=DICE_P[int(action)]))  # 0..5
        return super().step(d)


def transition(board, s, d):
    """Deterministic rule for square s (1-indexed) and dice value d (1..6) -> (s', reward, done)."""
    n = board["n"]; t = s + d
    if t > n: return s, R_INVALID, False
    if t == n: return n, R_GOAL, True
    if t in board["ladders"]: return board["ladders"][t], R_LADDER, False
    if t in board["snakes"]: return board["snakes"][t], R_SNAKE, False
    return t, R_NORMAL, False


def exact_solution(board):
    n = board["n"]; V = np.zeros(n + 1); Q = np.zeros((n + 1, 2))
    for _ in range(100_000):
        Vn = V.copy()
        for s in range(1, n):
            for m in range(2):
                q = 0.0
                for d in range(1, 7):
                    s2, r, done = transition(board, s, d)
                    q += DICE_P[m, d - 1] * (r + (0 if done else GAMMA * V[s2]))
                Q[s, m] = q
            Vn[s] = Q[s].max()
        if np.abs(Vn - V).max() < 1e-10: V = Vn; break
        V = Vn
    pi = Q.argmax(1)
    # exact expected number of turns to finish under pi: E[s] = 1 + sum P * E[s']
    A = np.eye(n + 1); b = np.zeros(n + 1)
    for s in range(1, n):
        b[s] = 1
        for d in range(1, 7):
            s2, _, done = transition(board, s, d)
            if not done: A[s, s2] -= DICE_P[pi[s], d - 1]
    A[n, n] = 1
    E = np.linalg.solve(A[1:, 1:], b[1:])
    return pi, E[0], V[1]


def policy_stats(board, ms, act, episodes=2000, seed=123):
    env = RandomDiceEnv(board, ms); env.reset(seed=seed)
    R, L, W = [], [], []
    for _ in range(episodes):
        o, _ = env.reset(); r_tot = steps = 0; done = False
        while not done:
            o, r, te, tr, _ = env.step(act(o)); r_tot += r; steps += 1; done = te or tr
        R.append(r_tot); L.append(steps); W.append(float(te))
    return float(np.mean(R)), float(np.mean(L)), float(np.mean(W))


def train(algo, board, ms, episodes, seed, alpha=0.05):
    rng = np.random.default_rng(seed)
    env = RandomDiceEnv(board, ms); env.reset(seed=seed)
    Q = np.zeros((board["n"], 2)); lens = []; rets = []
    decay = int(0.6 * episodes)

    def pick(o, eps):
        if rng.random() < eps: return int(rng.integers(2))
        q = Q[o]; return int(rng.choice(np.flatnonzero(q == q.max())))

    for ep in range(episodes):
        eps = max(0.05, 1 - 0.95 * ep / decay)
        o, _ = env.reset(); a = pick(o, eps); done = False; R = L = 0
        while not done:
            o2, r, te, tr, _ = env.step(a); a2 = pick(o2, eps)
            tgt = r if te else r + GAMMA * (Q[o2].max() if algo == "QLearning" else Q[o2, a2])
            Q[o, a] += alpha * (tgt - Q[o, a]); o, a, done = o2, a2, te or tr; R += r; L += 1
        lens.append(L); rets.append(R)
    return Q, lens, rets


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    eps_map = {"Exp1_N30": 20_000, "Exp2_N50": 40_000, "Exp3_N100": 80_000}
    out = []
    for c in CONFIGS:
        board, ms = build(c); ms = ms * 2
        pi, e_len, v0 = exact_solution(board)
        o_ret, o_len, o_win = policy_stats(board, ms, lambda o: int(pi[o + 1]))
        one = policy_stats(board, ms, lambda o: 0)
        two = policy_stats(board, ms, lambda o: 1)
        row = {"cfg": c, "exact_opt_expected_turns": e_len, "opt_sim": [o_ret, o_len, o_win],
               "always_one_die": one, "always_two_dice_min": two, "algos": {}}
        print(f"\n{c}: exact optimum expected turns={e_len:.2f} (sim {o_len:.2f}); always-1-die {one[1]:.2f}; always-min2 {two[1]:.2f}")
        for a in ("QLearning", "SARSA"):
            res = []
            for seed in range(3):
                Q, lens, rets = train(a, board, ms, eps_map[c], seed)
                st = policy_stats(board, ms, lambda o: int(np.argmax(Q[o])))
                agree = float(np.mean(np.argmax(Q[:-1], 1) == pi[1:board["n"]]))
                res.append(dict(ret=st[0], turns=st[1], win=st[2], policy_agreement=agree,
                                lengths=lens[::50], returns=rets[::50]))
            row["algos"][a] = res
            print(f"  {a}: turns {np.mean([r['turns'] for r in res]):.2f} win {np.mean([r['win'] for r in res]):.3f} "
                  f"return {np.mean([r['ret'] for r in res]):.1f} (opt {o_ret:.1f}) agree {np.mean([r['policy_agreement'] for r in res]):.2f}", flush=True)
        out.append(row)
    json.dump(out, open(RESULTS / "random_dice.json", "w"))
