"""Train Q-Learning, SARSA (tabular) and DQN, PPO, A2C (stable-baselines3) on 3 boards."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from paths import RUNS
from sl_env import CONFIGS, Recorder, SnakesLaddersEnv, bfs_min_moves, build

OUT = RUNS
ALGOS = ["QLearning", "SARSA", "DQN", "PPO", "A2C"]
SEEDS = [0, 1, 2]


def evaluate(act_fn, board, max_steps, n_eval=100):
    """Greedy evaluation on fresh episodes (env is deterministic -> a policy gives one trajectory,
    we still run n_eval resets to be explicit)."""
    env = SnakesLaddersEnv(board, max_steps)
    rets, lens, succ = [], [], []
    for _ in range(n_eval):
        o, _ = env.reset(); R = L = 0; done = False
        while not done:
            o, r, te, tr, _ = env.step(act_fn(o)); R += r; L += 1; done = te or tr
        rets.append(R); lens.append(L); succ.append(float(te))
    return dict(eval_return=float(np.mean(rets)), eval_moves=float(np.mean(lens)), eval_success=float(np.mean(succ)))


def tabular(algo, board, max_steps, episodes, seed):
    rng = np.random.default_rng(seed)
    env = Recorder(SnakesLaddersEnv(board, max_steps))
    n = board["n"]
    Q = np.zeros((n, 6))
    alpha, gamma, eps_start, eps_end = 0.1, 0.99, 1.0, 0.05
    decay_eps = int(0.6 * episodes)

    def pick(o, eps):  # epsilon-greedy
        if rng.random() < eps:
            return int(rng.integers(6))
        q = Q[o]
        return int(rng.choice(np.flatnonzero(q == q.max())))  # random tie-break

    for ep in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / decay_eps)
        o, _ = env.reset(seed=int(seed) if ep == 0 else None)
        a = pick(o, eps); done = False
        while not done:
            o2, r, te, tr, _ = env.step(a)
            a2 = pick(o2, eps)
            if te:
                target = r
            elif algo == "QLearning":
                target = r + gamma * Q[o2].max()
            else:  # SARSA: bootstrap on the action actually taken next
                target = r + gamma * Q[o2, a2]
            Q[o, a] += alpha * (target - Q[o, a])
            o, a, done = o2, a2, te or tr
    ev = evaluate(lambda s: int(np.argmax(Q[s])), board, max_steps)
    return env, ev, Q


def sb3_train(algo, board, max_steps, steps, seed):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import A2C, DQN, PPO
    env = Recorder(SnakesLaddersEnv(board, max_steps))
    kw = dict(seed=seed, verbose=0, device="cpu")
    if algo == "DQN":
        m = DQN("MlpPolicy", env, learning_rate=1e-3, buffer_size=50_000, learning_starts=1000, batch_size=64,
                gamma=0.99, train_freq=4, target_update_interval=500, exploration_fraction=0.4,
                exploration_final_eps=0.05, policy_kwargs=dict(net_arch=[64, 64]), **kw)
    elif algo == "PPO":
        m = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=512, batch_size=64, n_epochs=10, gamma=0.99,
                ent_coef=0.01, policy_kwargs=dict(net_arch=[64, 64]), **kw)
    else:
        m = A2C("MlpPolicy", env, learning_rate=7e-4, n_steps=8, gamma=0.99, ent_coef=0.01,
                policy_kwargs=dict(net_arch=[64, 64]), **kw)
    m.learn(total_timesteps=steps)
    ev = evaluate(lambda s: int(m.predict(s, deterministic=True)[0]), board, max_steps)
    return env, ev


def job(args):
    cfg, algo, seed = args
    board, max_steps = build(cfg)
    c = CONFIGS[cfg]
    t0 = time.time()
    if algo in ("QLearning", "SARSA"):
        env, ev, _ = tabular(algo, board, max_steps, c["episodes"], seed)
    else:
        env, ev = sb3_train(algo, board, max_steps, c["steps"], seed)
    res = dict(cfg=cfg, algo=algo, seed=seed, returns=env.returns, lengths=env.lengths,
               successes=env.successes, secs=time.time() - t0, **ev)
    with open(f"{OUT}/{cfg}__{algo}__{seed}.json", "w") as f:
        json.dump(res, f)
    print(f"done {cfg} {algo} s{seed} {res['secs']:.0f}s eval_success={ev['eval_success']:.2f} moves={ev['eval_moves']:.1f}", flush=True)
    return cfg, algo, seed


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(c, a, s) for c in CONFIGS for a in ALGOS for s in SEEDS
            if not os.path.exists(f"{OUT}/{c}__{a}__{s}.json")]
    # biggest first for better packing
    jobs.sort(key=lambda j: -CONFIGS[j[0]]["steps"])
    workers = min(os.cpu_count() or 4, 8)
    print(f"{len(jobs)} jobs, {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(job, jobs))
    for c in CONFIGS:
        b, _ = build(c)
        print(c, "BFS optimal moves:", bfs_min_moves(b["n"], {**b["snakes"], **b["ladders"]}))
