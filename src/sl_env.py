"""Smart Dice Board Game (Snakes & Ladders) as a Gymnasium environment.

Core variant: the AGENT chooses the dice value (action 0..5 -> dice 1..6).
Reward table (from the course spec):
    reach final square +100 | ladder +20 | normal square -1 | snake -20 | invalid move -10
Invalid-move rule (documented): a move that would overshoot square N is *penalised
(-10) and the agent stays where it is*; the step still counts as a move.
Observation: Discrete(N) (position-1). SB3 one-hot encodes Discrete spaces automatically.
"""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

R_GOAL, R_LADDER, R_NORMAL, R_SNAKE, R_INVALID = 100, 20, -1, -20, -10


def make_board(n, n_snakes, n_ladders, seed, min_opt=0):
    """Random but reproducible board. All snake/ladder end points are distinct squares
    (no chaining), never square 1 or N, and the goal is verified reachable by BFS."""
    rng = np.random.default_rng(seed)
    while True:
        used, snakes, ladders = {1, n}, {}, {}
        min_gap = max(3, n // 10)
        tries = 0
        while len(ladders) < n_ladders and tries < 10_000:
            tries += 1
            a, b = sorted(rng.choice(np.arange(2, n), 2, replace=False))
            if min_gap <= b - a <= n // 3 and a not in used and b not in used:
                ladders[int(a)] = int(b); used |= {a, b}
        tries = 0
        while len(snakes) < n_snakes and tries < 10_000:
            tries += 1
            a, b = sorted(rng.choice(np.arange(2, n), 2, replace=False))
            if b - a >= min_gap and a not in used and b not in used:
                snakes[int(b)] = int(a); used |= {a, b}
        opt = bfs_min_moves(n, {**snakes, **ladders})
        if len(ladders) == n_ladders and len(snakes) == n_snakes and opt is not None and opt >= min_opt and not has_reward_cycle(n, snakes, ladders):
            return {"n": n, "snakes": snakes, "ladders": ladders}


def has_reward_cycle(n, snakes, ladders):
    """True if some loop of moves yields positive total reward (Bellman-Ford). Such boards let
    the agent farm ladder bonuses forever instead of finishing (reward-hacking), so the core
    experiments reject them."""
    edges = []
    for s in range(1, n):
        for d in range(1, 7):
            t = s + d
            if t >= n:
                continue
            if t in ladders: edges.append((s, ladders[t], R_LADDER))
            elif t in snakes: edges.append((s, snakes[t], R_SNAKE))
            else: edges.append((s, t, R_NORMAL))
    best = [0.0] * (n + 1)
    for _ in range(n + 2):
        ch = False
        for a, b, w in edges:
            if best[a] + w > best[b] + 1e-9:
                best[b] = best[a] + w; ch = True
        if not ch:
            return False
    return True


def bfs_min_moves(n, jumps):
    """Minimum number of dice choices from square 1 to N (exact landing on N required)."""
    dist = {1: 0}
    q = deque([1])
    while q:
        s = q.popleft()
        if s == n:
            return dist[s]
        for d in range(1, 7):
            t = s + d
            if t > n:
                continue
            t = jumps.get(t, t)
            if t not in dist:
                dist[t] = dist[s] + 1
                q.append(t)
    return None


def bfs_policy(n, jumps):
    """Optimal action (0..5) for every square via BFS distances to N (backward value iteration)."""
    INF = 10 ** 9
    dist = [INF] * (n + 1)
    dist[n] = 0
    changed = True
    while changed:
        changed = False
        for s in range(1, n):
            for d in range(1, 7):
                t = s + d
                if t > n:
                    continue
                t = jumps.get(t, t)
                if dist[t] + 1 < dist[s]:
                    dist[s] = dist[t] + 1
                    changed = True
    return dist


class SnakesLaddersEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, board, max_steps=200):
        super().__init__()
        self.n = board["n"]
        self.snakes, self.ladders = board["snakes"], board["ladders"]
        self.jumps = {**self.snakes, **self.ladders}
        self.max_steps = max_steps
        self.observation_space = spaces.Discrete(self.n)
        self.action_space = spaces.Discrete(6)
        self.pos, self.t = 1, 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos, self.t = 1, 0
        return self.pos - 1, {}

    def step(self, action):
        self.t += 1
        target = self.pos + int(action) + 1
        terminated = False
        if target > self.n:
            reward = R_INVALID
        elif target == self.n:
            self.pos, reward, terminated = target, R_GOAL, True
        elif target in self.ladders:
            self.pos, reward = self.ladders[target], R_LADDER
        elif target in self.snakes:
            self.pos, reward = self.snakes[target], R_SNAKE
        else:
            self.pos, reward = target, R_NORMAL
        truncated = (not terminated) and self.t >= self.max_steps
        return self.pos - 1, float(reward), terminated, truncated, {"success": terminated}


class Recorder(gym.Wrapper):
    """Logs (return, length, success) of every finished episode."""

    def __init__(self, env):
        super().__init__(env)
        self.returns, self.lengths, self.successes = [], [], []
        self._r = self._l = 0

    def reset(self, **kw):
        self._r = self._l = 0
        return self.env.reset(**kw)

    def step(self, a):
        o, r, te, tr, info = self.env.step(a)
        self._r += r; self._l += 1
        if te or tr:
            self.returns.append(self._r); self.lengths.append(self._l); self.successes.append(float(te))
        return o, r, te, tr, info


CONFIGS = {
    "Exp1_N30": dict(n=30, n_snakes=3, n_ladders=3, seed=1, min_opt=5, max_steps=100, steps=40_000, episodes=3_000),
    "Exp2_N50": dict(n=50, n_snakes=5, n_ladders=5, seed=2, min_opt=7, max_steps=150, steps=80_000, episodes=6_000),
    "Exp3_N100": dict(n=100, n_snakes=8, n_ladders=8, seed=3, min_opt=12, max_steps=300, steps=200_000, episodes=15_000),
}


def build(cfg_name):
    c = CONFIGS[cfg_name]
    board = make_board(c["n"], c["n_snakes"], c["n_ladders"], c["seed"], c["min_opt"])
    return board, c["max_steps"]
