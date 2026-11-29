"""Challenge 3 - dynamic board (N=30, 3 snakes + 3 ladders, new random board every episode).
A position-only agent cannot know the current board, so the observation must include it:
  'full'  : one-hot position (N) + jump-offset vector for every square (N)   [full information]
  'local' : position/N + for each dice value the landing offset and an invalid flag [one-move lookahead]
Train PPO on 200 boards, test on 50 UNSEEN boards (generalisation), compare with BFS optimum, a random
policy and a position-only tabular agent (adaptation experiment: board swapped once mid-training)."""
import json, os
import gymnasium as gym
import numpy as np
from gymnasium import spaces
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import FIGURES, RESULTS
from sl_env import SnakesLaddersEnv, make_board, bfs_min_moves

N, MS = 30, 100


def boards(seeds):
    return [make_board(N, 3, 3, s, min_opt=5) for s in seeds]


class DynamicEnv(gym.Env):
    def __init__(self, pool, mode, seed=0):
        super().__init__()
        self.pool, self.mode = pool, mode; self.rng = np.random.default_rng(seed)
        dim = 2 * N if mode == "full" else 13
        self.observation_space = spaces.Box(-1, 1, (dim,), np.float32); self.action_space = spaces.Discrete(6)

    def _obs(self):
        s, b = self.env.pos, self.board; jumps = {**b["snakes"], **b["ladders"]}
        if self.mode == "full":
            o = np.zeros(2 * N, np.float32); o[s - 1] = 1
            for a, t in jumps.items(): o[N + a - 1] = (t - a) / N
            return o
        o = np.zeros(13, np.float32); o[0] = s / N
        for d in range(1, 7):
            t = s + d
            if t > N: o[7 + d - 1] = 1; continue
            o[d] = (jumps.get(t, t) - s) / N
        return o

    def reset(self, *, seed=None, options=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        self.board = self.pool[int(self.rng.integers(len(self.pool)))] if options is None else options["board"]
        self.env = SnakesLaddersEnv(self.board, MS); self.env.reset()
        return self._obs(), {}

    def step(self, a):
        _, r, te, tr, info = self.env.step(a); return self._obs(), r, te, tr, info


def evaluate(mode, act, test):
    env = DynamicEnv(test, mode); ratios, succ = [], []
    for b in test:
        o, _ = env.reset(options={"board": b}); done = False; L = 0
        while not done:
            o, r, te, tr, _ = env.step(act(o)); done = te or tr; L += 1
        opt = bfs_min_moves(N, {**b["snakes"], **b["ladders"]}); succ.append(te); ratios.append(L / opt if te else np.nan)
    return dict(success=float(np.mean(succ)), moves_over_opt=float(np.nanmean(ratios)),
                optimal=float(np.mean([r == 1 for r in ratios])))


def train_ppo(mode, train, test, steps):
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    env = DynamicEnv(train, mode, seed=0)
    m = PPO("MlpPolicy", env, n_steps=1024, batch_size=128, ent_coef=0.01, gamma=0.99, seed=0, device="cpu",
            policy_kwargs=dict(net_arch=[128, 128]), verbose=0)
    m.learn(steps)
    return mode, evaluate(mode, lambda o: int(m.predict(o, deterministic=True)[0]), test)


def adaptation(ep_before=3000, ep_after=3000, seed=0):
    """Position-only tabular Q-Learning; board A for ep_before episodes then board B (ε reset to 0.3 vs kept 0.05)."""
    A, B = boards([101])[0], boards([102])[0]; res = {}
    for name, eps_reset in (("keep eps=0.05", 0.05), ("reset eps=0.3", 0.3)):
        rng = np.random.default_rng(seed); Q = np.zeros((N + 1, 6)); lens = []
        for ep in range(ep_before + ep_after):
            b = A if ep < ep_before else B
            e = max(.05, 1 - .95 * ep / (.6 * ep_before)) if ep < ep_before else eps_reset
            env = SnakesLaddersEnv(b, MS); env.reset(); s = 1; done = False; L = 0
            while not done:
                a = int(rng.integers(6)) if rng.random() < e else int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
                o2, r, te, tr, _ = env.step(a); s2 = o2 + 1
                Q[s, a] += .1 * (r + (0 if te else .99 * Q[s2].max()) - Q[s, a]); s = s2; done = te or tr; L += 1
            lens.append(L)
        res[name] = lens
    optA, optB = (bfs_min_moves(N, {**x["snakes"], **x["ladders"]}) for x in (A, B))
    return res, optA, optB


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    train, test = boards(range(200, 400)), boards(range(1000, 1050))
    steps = 400_000
    with ProcessPoolExecutor(2) as ex:
        futs = [ex.submit(train_ppo, m, train, test, steps) for m in ("full", "local")]
        out = {m: r for m, r in (f.result() for f in futs)}
    rng = np.random.default_rng(0)
    out["random policy"] = evaluate("local", lambda o: int(rng.integers(6)), test)
    # fixed-board baseline: position-only tabular Q trained on ONE board, applied to unseen boards
    b0 = train[0]; rq = np.random.default_rng(0); Q = np.zeros((N + 1, 6))
    for ep in range(4000):
        e = max(.05, 1 - ep / 2400); env = SnakesLaddersEnv(b0, MS); env.reset(); s = 1; done = False
        while not done:
            a = int(rq.integers(6)) if rq.random() < e else int(rq.choice(np.flatnonzero(Q[s] == Q[s].max())))
            o2, r, te, tr, _ = env.step(a); s2 = o2 + 1
            Q[s, a] += .1 * (r + (0 if te else .99 * Q[s2].max()) - Q[s, a]); s = s2; done = te or tr
    out["position-only Q (trained on 1 board)"] = evaluate("local", lambda o: int(np.argmax(Q[int(round(o[0] * N))])), test)
    res, optA, optB = adaptation()
    out["adaptation"] = {k: [float(np.mean(v[i:i + 100])) for i in range(0, len(v), 100)] for k, v in res.items()}
    out["adaptation_opt"] = [optA, optB]
    json.dump(out, open(RESULTS / "dynamic_board.json", "w"), indent=1)
    for k, v in out.items():
        if k not in ("adaptation", "adaptation_opt"): print(k, v)
    plt.figure(figsize=(8, 4))
    for k, v in out["adaptation"].items(): plt.plot(np.arange(len(v)) * 100, v, label=k)
    plt.axvline(3000, color="k", ls=":"); plt.yscale("log"); plt.xlabel("episode (board swapped at 3000)"); plt.ylabel("moves/episode (avg of 100)")
    plt.legend(); plt.grid(alpha=.3); plt.title("Adaptation: position-only Q-Learning after board change"); plt.tight_layout()
    plt.savefig(FIGURES / "dynamic_adaptation.png", dpi=130)
