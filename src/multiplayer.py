"""Challenge 4 - two players race on the same board (random dice, mode decision from Challenge 1).
Each turn the mover chooses dice mode (0: one die, 1: lower of two dice) and moves; first to land exactly on N wins.
Players do not interact on the board (no captures). The RL agent sees (own square, opponent square) and learns by
tabular Q-learning against a fixed rule-based opponent; reward +1 win, -1 loss, 0 otherwise. Who moves first is random.
Opponents: 'one-die' (rule), 'random-mode', 'solo-optimal' (optimal single-player policy from value iteration)."""
import json
import numpy as np

from paths import RESULTS
from random_dice import DICE_P, exact_solution, transition
from sl_env import build

GAMMA = 0.99


def roll(b, s, m, rng):
    d = int(rng.choice(6, p=DICE_P[m])) + 1
    s2, _, done = transition(b, s, d); return s2, done


def play(b, agent_act, opp_act, rng, learn=None, max_rounds=300):
    """One game. agent_act(sa, so)->mode. learn(s,a,r,s2,done) called after each agent decision completes."""
    sa = so = 1; agent_first = rng.random() < .5; n = b["n"]
    pending = None  # (state, action) waiting for the opponent's reply before the update
    for rnd in range(max_rounds):
        order = ("a", "o") if agent_first else ("o", "a")
        for who in order:
            if who == "o":
                so, won = roll(b, so, opp_act(so, rng), rng)
                if won:
                    if learn and pending: learn(*pending, -1.0, None, True)
                    return -1
            else:
                if learn and pending: learn(*pending, 0.0, (sa, so), False); pending = None
                a = agent_act(sa, so); pending = ((sa, so), a)
                sa, won = roll(b, sa, a, rng)
                if won:
                    if learn: learn(*pending, 1.0, None, True)
                    return 1
        # end of round
    if learn and pending: learn(*pending, 0.0, None, True)
    return 0


def run(c, episodes, seeds=3):
    b, _ = build(c); n = b["n"]; pi, _, _ = exact_solution(b); out = {}
    opps = {"one-die": lambda so, rng: 0, "random-mode": lambda so, rng: int(rng.integers(2)),
            "solo-optimal": lambda so, rng: int(pi[so])}
    for oname, oact in opps.items():
        wins, mirror = [], None
        for seed in range(seeds):
            rng = np.random.default_rng(seed); Q = np.zeros((n + 1, n + 1, 2)); st = {"e": 1.0}
            def act(sa, so):
                if rng.random() < st["e"]: return int(rng.integers(2))
                q = Q[sa, so]; return int(rng.choice(np.flatnonzero(q == q.max())))
            def learn(s, a, r, s2, done):
                Q[s[0], s[1], a] += .05 * (r + (0 if done else GAMMA * Q[s2[0], s2[1]].max()) - Q[s[0], s[1], a])
            for ep in range(episodes):
                st["e"] = max(.05, 1 - .95 * ep / (.6 * episodes)); play(b, act, oact, rng, learn)
            st["e"] = 0.0; er = np.random.default_rng(999)
            res = [play(b, act, oact, er) for _ in range(3000)]
            wins.append((np.mean([r == 1 for r in res]), np.mean([r == -1 for r in res])))
        # reference: a copy of the opponent's own rule against the opponent (what 'no learning' gives)
        er = np.random.default_rng(5); ref = [play(b, lambda sa, so: oact(sa, er), oact, er) for _ in range(3000)]
        out[oname] = dict(win=float(np.mean([w[0] for w in wins])), loss=float(np.mean([w[1] for w in wins])),
                          win_per_seed=[float(w[0]) for w in wins], mirror_win=float(np.mean([r == 1 for r in ref])))
        print(c, oname, out[oname], flush=True)
    return out


if __name__ == "__main__":
    res = {"Exp1_N30": run("Exp1_N30", 80_000), "Exp2_N50": run("Exp2_N50", 150_000)}
    json.dump(res, open(RESULTS / "multiplayer.json", "w"), indent=1)
