"""Challenge 2 - one limited 'snake shield' per game, on the random-dice game (where it matters:
with agent-chosen dice the agent can already steer around snakes).
State = (position, shield_left in {0,1}). Action = (dice mode, use_shield): 4 actions.
Using the shield on a turn consumes it whether or not it was needed; if the roll lands on a snake head
the snake is ignored (agent stays on that square, reward -1). Exact optimum by value iteration on (pos, shield)."""
import json
import numpy as np

from paths import RESULTS
from random_dice import DICE_P, GAMMA
from sl_env import CONFIGS, build, R_GOAL, R_INVALID, R_LADDER, R_NORMAL, R_SNAKE


def move(b, s, d, shield_used):
    n = b["n"]; t = s + d
    if t > n: return s, R_INVALID, False
    if t == n: return n, R_GOAL, True
    if t in b["ladders"]: return b["ladders"][t], R_LADDER, False
    if t in b["snakes"]: return (t, R_NORMAL, False) if shield_used else (b["snakes"][t], R_SNAKE, False)
    return t, R_NORMAL, False


def step(b, s, k, a, rng):
    m, u = a // 2, a % 2; use = bool(u and k)
    d = int(rng.choice(6, p=DICE_P[m])) + 1
    s2, r, done = move(b, s, d, use)
    return s2, (0 if (u and k) else k), r, done


def exact(b, shield):
    n = b["n"]; K = 2 if shield else 1; A = 4 if shield else 2
    Q = np.zeros((n + 1, K, A)); V = np.zeros((n + 1, K))
    for _ in range(100_000):
        for s in range(1, n):
            for k in range(K):
                for a in range(A):
                    m, u = (a // 2, a % 2) if shield else (a, 0); use = bool(u and k); k2 = 0 if (u and k) else k
                    q = 0.0
                    for d in range(1, 7):
                        s2, r, done = move(b, s, d, use); q += DICE_P[m, d - 1] * (r + (0 if done else GAMMA * V[s2, k2]))
                    Q[s, k, a] = q
        Vn = Q.max(2); Vn[n] = 0
        if np.abs(Vn - V).max() < 1e-9: V = Vn; break
        V = Vn
    return Q, V


def stats(b, ms, act, shield, episodes, seed):
    rng = np.random.default_rng(seed); R, L, W = [], [], []
    for _ in range(episodes):
        s, k, done, ret, t = 1, int(shield), False, 0, 0
        while not done and t < ms:
            a = act(s, k); m, u = (a // 2, a % 2) if shield else (a, 0)
            a2 = m * 2 + u; s, k, r, done = step(b, s, k, a2, rng); ret += r; t += 1
        R.append(ret); L.append(t); W.append(done)
    return float(np.mean(R)), float(np.mean(L)), float(np.mean(W))


def q_learn(b, ms, episodes, seed, shield):
    rng = np.random.default_rng(seed); n = b["n"]; A = 4 if shield else 2
    Q = np.zeros((n + 1, 2, A)); decay = .6 * episodes
    for ep in range(episodes):
        e = max(.05, 1 - .95 * ep / decay); s, k, done, t = 1, int(shield), False, 0
        while not done and t < ms:
            a = int(rng.integers(A)) if rng.random() < e else int(rng.choice(np.flatnonzero(Q[s, k] == Q[s, k].max())))
            m, u = (a // 2, a % 2) if shield else (a, 0)
            s2, k2, r, done = step(b, s, k, m * 2 + u, rng)
            Q[s, k, a] += .05 * (r + (0 if done else GAMMA * Q[s2, k2].max()) - Q[s, k, a]); s, k = s2, k2; t += 1
    return Q


if __name__ == "__main__":
    EP = {"Exp1_N30": 30_000, "Exp2_N50": 60_000, "Exp3_N100": 100_000}; out = []
    for c in CONFIGS:
        b, ms = build(c); ms *= 2; row = dict(cfg=c)
        for shield in (False, True):
            Q, V = exact(b, shield); pol = Q.argmax(2)
            o = stats(b, ms, lambda s, k: int(pol[s, k]), shield, 3000, 1)
            res = []
            for seed in range(3):
                Ql = q_learn(b, ms, EP[c], seed, shield)
                res.append(stats(b, ms, lambda s, k: int(np.argmax(Ql[s, k])), shield, 3000, 1))
            row["shield" if shield else "no_shield"] = dict(opt_turns=o[1], opt_return=o[0], q_turns=float(np.mean([r[1] for r in res])),
                                                        q_return=float(np.mean([r[0] for r in res])), q_win=float(np.mean([r[2] for r in res])))
            if shield:  # when does the optimal policy spend the shield?
                spend = [s for s in range(1, b["n"]) if pol[s, 1] % 2 == 1]; row["opt_shield_squares"] = spend
        out.append(row); print(row, flush=True)
    json.dump(out, open(RESULTS / "special_action.json", "w"), indent=1)
