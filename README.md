# Smart Dice Board Game (Snakes & Ladders) – RL Project

An agent learns to play a Snakes and Ladders board by choosing the dice value. The project has a Gymnasium environment, 5 RL algorithms (Q-Learning, SARSA, DQN, PPO, A2C), 3 board sizes (30/50/100) with 3 seeds each, and 6 advanced challenges.

- **Notebook:** [`Project2_Smart_Dice_Snakes_Ladders_RL.ipynb`](Project2_Smart_Dice_Snakes_Ladders_RL.ipynb) has the whole project: code, saved results, figures and the report answers.
- **Web interface:** `python web/app.py` to play the boards, train a tabular agent live and compare the five algorithms.

![Playing a board with the trained agent, and training Q-Learning live](assets/screenshots/web_play.png)

![Episodes to converge for the five algorithms on the three boards](assets/screenshots/web_compare.png)

![Saved training curves on the 50-square board](assets/screenshots/web_curves.png)

## Project structure

```
.
├── README.md
├── requirements.txt
├── Project2_Smart_Dice_Snakes_Ladders_RL.ipynb
├── src/                 source code (table below)
├── results/
│   ├── runs/            one JSON per board, algorithm and seed (core experiments)
│   ├── logs/            console output of the demo, checks and training scripts
│   ├── summary.csv      summary table of the core experiments
│   └── *.json           one result file per challenge
├── figures/             all plots
├── web/                 web interface (see web/README.md)
└── assets/screenshots/  images used in this README
```

| File in `src/` | Purpose | Output |
|---|---|---|
| `sl_env.py` | `SnakesLaddersEnv` (gymnasium), board generator, BFS optimum, reward-cycle check | none |
| `paths.py` | project folder locations | none |
| `run_experiments.py` | trains Q-Learning, SARSA (own tabular, ε-greedy) and DQN, PPO, A2C (stable-baselines3) | `results/runs/` |
| `analyze.py` | summary table and core plots | `results/summary.csv`, `figures/` |
| `demo.py` | one random-policy game and a 200-game average (before) vs the learned policy (after) | console |
| `report_checks.py` | value-iteration reference and fewer-episodes check used in "Report questions" | console |
| `random_dice.py` | Challenge 1 | `results/random_dice.json` |
| `special_action.py` | Challenge 2 | `results/special_action.json` |
| `dynamic_board.py` | Challenge 3 | `results/dynamic_board.json`, `figures/dynamic_adaptation.png` |
| `multiplayer.py` | Challenge 4 | `results/multiplayer.json` |
| `large_boards.py` | Challenge 5 | `results/large_boards.json` |
| `reward_shaping.py` | Challenge 6 | `results/reward_shaping.json`, `figures/reward_shaping.png` |

## Setup

The commands are for PowerShell, run from the project root.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

## Usage

### Notebook

Open the notebook in VS Code or Jupyter and run all cells. It trains nothing: tables and curves are computed from the saved files in `results/`. Set `RUN_TRAINING = True` in the setup cell to retrain; new results go to `results_rerun/`, so the saved ones are kept. The notebook trains one run at a time, so the scripts below are faster for a full retrain.

### Web interface

```powershell
python web/app.py
```

It opens at http://127.0.0.1:8767. On Windows you can also double-click `web/run.bat`.

### Scripts

Core experiments, then the table and plots, then the demo:

```powershell
python src/run_experiments.py
```

```powershell
python src/analyze.py
```

```powershell
python src/demo.py
```

`run_experiments.py` skips runs that already have a file in `results/runs/`; delete those files to retrain. Deep RL runs on the CPU on purpose (the 64×64 network is faster there than on a GPU).

Each challenge script runs on its own and overwrites its result file, for example:

```powershell
python src/random_dice.py
```

To save the demo output to its log file:

```powershell
python src/demo.py | Out-File -Encoding utf8 results/logs/demo_output.txt
```

## MDP formulation
- State: square 1..N (`Discrete(N)`, SB3 one-hot encodes it). Action: dice value 1..6 (`Discrete(6)`) – the agent chooses the dice.
- Rewards (spec): goal +100, ladder +20, normal −1, snake −20, invalid −10.
- Invalid-move rule (documented): overshooting N is penalised −10 and the agent **stays put** (the move still counts). Exact landing on N is required.
- Episode ends at the goal (terminated) or at a step cap (truncated: 100/150/300 steps).
- Boards: reproducible random boards (3/3, 5/5, 8/8 snakes/ladders, `make_board`), shown in `figures/boards.png`.
  Boards are rejected if the goal is unreachable, if BFS optimum is too trivial (< 5/7/12 moves), or if they contain a **positive-reward cycle** (see finding 6).

## Algorithms and why
- **Q-Learning** (tabular, off-policy TD): `Q(s,a) += α[r + γ max Q(s',·) − Q]`. Exact fit for a small discrete MDP; baseline required by the spec.
- **SARSA** (tabular, on-policy TD): bootstraps on the action actually taken; compared against Q-Learning as the spec requires.
- **DQN** (SB3): Q-Learning with a neural net, replay buffer and target network; the value-based deep method (Challenge 5), generalises across states.
- **PPO** (SB3): clipped-objective policy-gradient actor-critic; the stable, standard policy-based method.
- **A2C** (SB3): synchronous advantage actor-critic; the simple fast on-policy actor-critic, a useful contrast to PPO.

Q-Learning and SARSA are included because the course document compares them; DQN, PPO and A2C are the three deep RL methods.

Budgets: tabular 3k/6k/15k episodes (α=0.1, γ=0.99, ε 1→0.05 linearly over 60%); SB3 40k/80k/200k steps.

## Results (3 seeds, greedy evaluation; full table in `results/summary.csv`)
BFS optimum: 5 / 7 / 12 moves. Evaluation success = 100 % for every algorithm and board.

| Board | Algorithm | Eval moves | Eval return | Optimal in seeds | Episodes to converge* | Train time (s) |
|---|---|---|---|---|---|---|
| N=30 | Q-Learning / SARSA | 5.0 / 5.0 | 138 / 138 | 3/3 / 3/3 | 1258 / 1266 | 0.3 |
| | DQN / PPO / A2C | 5.0 / 5.0 / 5.0 | 138 | 3/3 each | 1184 / 1485 / 743 | 27 / 39 / 35 |
| N=50 | Q-Learning / SARSA | 7.0 / 7.0 | 136 | 3/3 each | 2538 / 2520 | 0.6 |
| | DQN / PPO / A2C | 7.67 / 7.0 / 7.0 | 136.7 / 136 / 136 | **1/3** / 3/3 / 3/3 | 1490 / 1298 / 817 | 50 / 79 / 75 |
| N=100 | Q-Learning / SARSA | 12.0 / 12.0 | 133 / 131 | 3/3 each | 7176 / 7066 | 2.8 |
| | DQN / PPO / A2C | 12.0 / 12.0 / 12.0 | 133 / 133 / 131.7 | 3/3 each | 2434 / 840 / 443 | 154 / 199 / 183 |

\*Convergence criterion: first training episode where the rolling-100 mean of moves per episode (with exploration on) is ≤ 1.25 × BFS optimum.

Plots in `figures/`: `reward_vs_episodes.png`, `moves_vs_episodes.png`, `success_vs_episodes.png`, `qlearning_vs_sarsa.png`, `success_vs_env_steps.png`.

## Findings / answers (short)
1. **All five methods learn the BFS-optimal policy** (DQN missed it in 2 of 3 seeds on N=50, ending 1–2 moves longer). The RL agent is never told the shortest path; it discovers it from rewards.
2. **Episodes vs wall clock**: on N=100 the deep methods reach the convergence criterion in *fewer episodes* (A2C/PPO about 8–16× fewer than tabular, DQN about 3×; at N=30 PPO needed slightly more), but tabular methods are roughly 55–170× faster in *seconds*. The episode gap partly reflects the tabular ε schedule (see question 8). For a ≤100-state controllable board, tabular is the sensible choice.
3. **Q-Learning vs SARSA learn at almost the same speed**, and both reach the minimum number of moves. On N=100 their final paths differ: Q-Learning collects 133 and SARSA 131 in all 3 seeds (see question 6).
4. **Success rate is a weak signal**: even the random policy finishes within the step cap, so speed (moves) and return separate policies. Random baseline: 16.8 / 23.7 / 52.5 moves vs 5 / 7 / 12 after training (`results/logs/demo_output.txt`).
5. **Larger boards** need more episodes: with only 750 episodes Q-Learning is optimal in 5/5 seeds on N=30 (150 already suffices) but 3/5 on N=100. The convergence episodes in the table (~1.3k → 2.5k → 7k) overstate this, because ε decays over 60% of a budget that also grows with N.
6. **Reward hacking (Challenge 6 evidence)**: on an earlier N=50 board a loop of ladders (+20 each) followed by one snake gave +40 per cycle, and the learned Q-Learning policy looped forever (return 1170 with 0 % success) instead of finishing. This is why the final boards exclude positive-reward cycles; with the spec reward (+20/ladder) any board with such a cycle is exploitable.
7. **BFS vs RL**: on a known deterministic board BFS is exact and instant – RL gives nothing extra. RL is only justified when the transitions are unknown/stochastic, the board changes, or only samples are available (Challenges 1, 3).

## Report questions

**1. Why can this game be modeled as a Markov Decision Process?**
The next square and reward depend only on the current square and the chosen dice value, not on how the agent got there (Markov property). The MDP is: states S = {1…N}, actions A = {1…6}, transition function "add the dice value, then apply any snake or ladder; stay put if it overshoots N", the reward table above, discount γ=0.99, and N as the terminal state. In the core game transitions are deterministic. With random dice they become probabilities P(s'|s,a). The board must be fixed or included in the state: on a changing board the position alone is no longer Markov (Challenge 3). The step cap is treated as truncation by the training code, not as a terminal state.

**2. What is the difference between the state space and action space?**
The state space is the set of situations the agent can be in (the N squares). The action space is the set of choices available in a state (6 dice values). The environment determines the next state; the agent only picks the action. The Q-table has |S|×|A| = 6N entries. Extensions change them differently: the snake shield doubles the states (square, shield left) and has 4 actions; random dice reduces the actions to 2 dice modes.

**3. How does the reward function affect the learned policy?**
The agent maximises discounted return, which is not the same goal as "fewest moves". Goal-only and step-penalty rewards gave optimal paths on all four test boards. With the spec reward, a board with a ladder/snake loop of positive total reward makes looping optimal, and the agent never finishes (0/5). A +50 ladder or a +0.5-per-square progress bonus caused the same failure on every board. Potential-based shaping left the results unchanged, including the failure, since it preserves the optimal policy. On the core boards (no such loops) the spec reward's optimal policy also takes the minimum number of moves (question 10).

**4. What is the role of ε-greedy exploration?**
With probability ε the agent takes a random action, otherwise the action with the highest Q. Without exploration it can lock onto the first route that works and never try better ones. Q-Learning, SARSA and DQN use it: tabular ε decays linearly from 1 to 0.05 over 60% of the episodes, DQN's over 40% of its steps. Early exploration discovers ladders and the goal; later exploitation refines the path. Training move counts stay slightly above the greedy result because 5% of actions are still random. PPO and A2C do not use ε-greedy: they sample from their policy, with an entropy bonus to keep exploring.

**5. What is the difference between Q-Learning and SARSA?**
Both update Q(s,a) towards r + γ·(value of the next state). Q-Learning uses max Q(s',·), the best next action, even if it then explores (off-policy). SARSA uses Q(s',a') for the action it actually takes next, exploration included (on-policy). So Q-Learning estimates the value of the greedy policy, and SARSA the value of the ε-greedy policy it is following. Here their learning curves are nearly identical (`figures/qlearning_vs_sarsa.png`), with convergence at 1258/1266, 2538/2520 and 7176/7066 episodes.

**6. Why might Q-Learning converge to a different policy from SARSA?**
SARSA's values include the cost of its own random actions, so it can prefer a route where a mistake is cheaper. Q-Learning ignores that. On N=100, Q-Learning (3/3 seeds) takes the best route, 84 → snake to 67 → ladder to 97 → 100 (return 133, matching value iteration). SARSA (3/3 seeds) goes 79 → 85 → … → 100 and collects 131 in the same 12 moves. A likely reason is that exploration makes the snake-then-ladder route worth less to SARSA; I did not isolate this, for example by running SARSA with ε decayed to 0. On N=30 and N=50 differences are mostly between equally good paths (one SARSA seed on N=50 is slightly below the discounted optimum).

**7. How do the number and location of snakes and ladders affect learning?**
Location decides the optimal route, whether ladders can be farmed (a loop breaks the spec reward, question 3) and how far the shortest path is. A policy learned on one layout does not transfer: position-only Q-Learning finished only 18% of games on unseen boards. Two different N=100 boards with 8 snakes and 8 ladders converged at about 7200 (3 seeds) and 5700 (2 seeds) episodes with the same budget, so layout alone can change learning speed. I did **not** vary the number of snakes and ladders at a fixed board size, so these experiments cannot separate the effect of the count from that of board size. In general, ladders can shorten routes and give early positive feedback, while snakes add setbacks the agent must learn to avoid.

**8. Can the agent learn a good policy with fewer training episodes?**
Yes (`src/report_checks.py`, Q-Learning, 5 seeds, ε decaying over 60% of each budget):

| Board | Core budget | Smallest tested budget that was optimal in 5/5 seeds |
|---|---|---|
| N=30 | 3000 | 150 (the smallest tested) |
| N=50 | 6000 | 300 (the smallest tested) |
| N=100 | 15000 | 1500 (750 gave 3/5) |

So the core budgets are far larger than needed, and the "episodes to converge" figures mostly follow the ε schedule: the training-move criterion cannot be met while exploration is still high. The deep methods also converged in fewer episodes than tabular under that criterion (results table), at much higher run time; their smallest sufficient budgets were not tested.

**9. What happens when the board size increases?**
Episodes get longer (random policy: 16.8 → 23.7 → 52.5 moves for N=30/50/100), the Q-table grows as 6N, and more episodes are needed (question 8). Up to N=400, tabular Q-Learning still works and is much faster than DQN (Challenge 5), though it ended one move above the optimum on the N=200 board, as did DQN. Function approximation becomes necessary when the table no longer fits in memory or states are visited too rarely, which none of these boards reaches.

**10. How does the learned policy compare with the optimal policy obtained using BFS?**
All five algorithms reach the BFS minimum (5 / 7 / 12 moves) on the core boards, except DQN in 2 of 3 seeds on N=50 (8 moves). BFS minimises moves, while RL maximises discounted reward, so value iteration is the exact reference for the RL objective: it also gives 5 / 7 / 12 moves, with returns 138 / 136 / 133. Q-Learning matches its discounted return in every seed. The two objectives can still disagree: DQN's 8-move path on N=50 has an undiscounted return of 137, above the 7-move 136. Different paths with equal length and return are common.

### Research question: why use RL when BFS can find the shortest path?
For a known, fixed, deterministic board, don't: BFS is exact, instant and needs no training. RL becomes useful when BFS's assumptions fail:

- **Stochastic transitions** (random dice): the goal is a policy minimising expected cost, not one path. Value iteration solves this if the probabilities are known; RL learns from samples without them, here ending slightly above the exact optimum.
- **Unknown model**: BFS needs every snake and ladder in advance; model-free RL only needs to play.
- **Changing board**: BFS can simply be re-run if the new board is fully known. A trained network that sees one move ahead generalised to unseen boards (100% success, 1.03× optimal moves) without searching the whole board.
- **Large state spaces or an opponent**: search and exact planning become expensive, and function approximation or learned play can help.

The costs of RL are training time, no optimality guarantee in practice, sensitivity to seeds and hyper-parameters, and reward design mistakes (question 3). The classical algorithm is the better choice whenever the model is known and small enough to solve.

## Challenge 1 – Random dice (`src/random_dice.py`, results in `results/random_dice.json`)
MDP revision: the dice value is sampled by the environment; the agent's only decision is the dice **mode** (my design choice): 0 = one die, 1 = two dice, take the lower. Transitions are stochastic. Objective: maximum expected discounted return (γ=0.99). Reference optimum = value iteration on the known model + exact expected turns (linear solve), not BFS.
Tabular Q-Learning / SARSA, 20k/40k/80k episodes, α=0.05, 3 seeds, 2000 evaluation games each (greedy policy). Win rate is 100% everywhere.

| Board | Optimal expected turns | Always 1 die | Always min-of-2 | Q-Learning | SARSA | Policy agreement with optimum |
|---|---|---|---|---|---|---|
| N=30 | 15.12 | 16.86 | 22.01 | 15.53 | 15.50 | 77% / 72% |
| N=50 | 21.01 | 23.49 | 31.92 | 22.80 | 21.58 | 75% / 75% |
| N=100 | 49.82 | 54.36 | 115.18 | 51.55 | 53.84 | 78% / 78% |

Both learn a clearly better-than-fixed policy but stay slightly above the exact optimum; per-seed noise is large on the bigger boards (SARSA vs Q-Learning ordering flips between boards, so no conclusion about which is better). Policy agreement is below 100% partly because rarely visited squares are poorly estimated and some actions are near-ties. No plots were produced for this challenge.

## Challenge 2 – Limited special action: one snake shield (`src/special_action.py`, `results/special_action.json`)
Tested on the random-dice game (with agent-chosen dice the agent can already steer around snakes, so a shield adds little there). State = (square, shield left ∈ {0,1}); action = (dice mode, use shield) → 4 actions. Spending the shield consumes it whether or not it was needed; if the roll lands on a snake head the snake is ignored (the agent stays on that square, −1). Reference = exact value iteration on the extended state; Q-Learning 30k/60k/100k episodes, 3 seeds, 3000 evaluation games, expected turns to finish (lower is better).

| Board | Optimal, no shield | Optimal, with shield | Q-Learning, no shield | Q-Learning, with shield |
|---|---|---|---|---|
| N=30 | 15.02 | 12.82 | 15.39 | 14.78 |
| N=50 | 20.94 | 18.10 | 21.63 | **21.65** |
| N=100 | 49.40 | 44.84 | 53.66 | 45.85 |

- The shield is worth 2–5 turns under optimal play. The optimal policy spends it in stretches of squares just before a snake head (e.g. squares 18–22 on N=30), i.e. it is a *positional* decision, which is why the shield flag must be in the state.
- Q-Learning exploited it fully on N=100 (45.9 vs 44.8) and partly on N=30, but **not at all on N=50** (21.65, same as without a shield): with the doubled state space and the same training budget it had not found the use of the shield. More episodes or a lower learning rate would probably fix this; I did not test that. Win rate is 100% in all cases.

## Challenge 3 – Dynamic board (`src/dynamic_board.py`, `results/dynamic_board.json`, `figures/dynamic_adaptation.png`)
Setup: N=30, 3 snakes + 3 ladders, a new random board every episode (200 training boards, tested on 50 **unseen** boards, BFS optimum ≥ 5 moves). A position-only agent cannot know the board, so the observation includes it. PPO (2×128 MLP, 400k steps, 1 seed) with two observations: **full** = one-hot position + jump offset of every square; **local** = position + landing offset and invalid flag for each of the 6 dice values (one-move lookahead). Metrics are on the 50 unseen boards.

| Agent | Success | Moves / BFS optimum | Optimal on |
|---|---|---|---|
| Random policy | 100% | 3.09 | 0% |
| Position-only tabular Q (trained on 1 board) | 18% | 1.78 (successful games) | 2% |
| PPO, full board observation | 78% | 1.48 | 12% |
| PPO, local lookahead observation | **100%** | **1.03** | **84%** |

Findings:
- **Without the board in its observation the learned policy does not transfer** (18% success): it memorised one board's layout.
- **Generalisation works with the right observation, and more information was not better**: the local lookahead agent is near-optimal on boards it never saw, while the full-information agent (a harder 60-dim input where the network must infer shortest paths itself) failed 22% of games within the cap. This single-seed result probably reflects the 400k-step budget; I did not test longer training or more seeds.
- **Adaptation** (position-only Q-Learning, board swapped after 3000 episodes; plot in `figures/dynamic_adaptation.png`): both test boards happened to have BFS optimum 5. With ε kept at 0.05 the agent stayed at ≈6.2 moves/episode for about 2700 episodes after the swap and improved to ≈5.3 in the last 300. With ε reset to 0.3 it averaged ≈6.7 over the first 1500 episodes and ≈6.2 over the last 1500. These are training moves, so the higher ε adds random moves and the two curves do not compare policy quality directly. With one seed and one pair of boards, I draw no conclusion beyond "after a change the old values mislead the agent and it must unlearn them".

## Challenge 4 – Two players (`src/multiplayer.py`, `results/multiplayer.json`)
Two players race on the same board with random dice and the dice-mode decision from Challenge 1 (one die / lower of two); first to land exactly on N wins; no captures or blocking, so the game is a pure race. The agent sees (own square, opponent square), learns tabular Q-Learning (80k / 150k episodes, reward +1 win / −1 loss), first mover is random. 3 seeds, 3000 evaluation games each. "Mirror" = the opponent's own rule playing against itself (what no learning gives, ≈50%).

| Opponent | N=30 win rate (mirror) | N=50 win rate (mirror) |
|---|---|---|
| rule: always one die | 53.9% (50.3%) | 55.0% (50.4%) |
| rule: random mode | 58.1% (50.7%) | 61.2% (49.2%) |
| rule: optimal solo policy (value iteration) | 48.9% (50.2%) | 48.2% (51.7%) |

- The agent beats the weak rules (one die, random mode) by learning the better mode on the squares where it matters. The edge is modest (4–11 points) because the dice dominate a race game.
- Against the optimal solo policy the agent stays at ~48–49%. The players cannot block each other, so there is probably little to gain over that policy; the deficit is likely learning error from tabular Q on a 900–2500-state space with sparse ±1 reward (not tested).
- The opponent's square is part of the state, so the agent could change its risk-taking depending on who is ahead. I did not measure whether this helps.

## Challenge 5 – DQN vs tabular Q-Learning on larger boards (`src/large_boards.py`, `results/large_boards.json`)
Boards built by `make_large` (n/12.5 snakes and ladders, no reward cycles; the N=100 board here differs from the core Exp3 board). Spec reward, deterministic core game, 2 seeds. Q-Learning: 15k/40k/80k episodes; DQN (SB3, same hyper-parameters as core): 200k/400k/800k steps.

| Board | BFS optimum | Q-Learning moves | DQN moves | Q-Learning episodes to converge* | DQN episodes to converge* | Q-Learning time | DQN time |
|---|---|---|---|---|---|---|---|
| N=100 | 12 | 12 / 12 | 12 / 12 | ≈5,700 | ≈2,300 | 2 s | 113 s |
| N=200 | 16 | 17 / 17 | 17 / 17 | ≈20,300 | ≈3,900 | 10 s | 214 s |
| N=400 | 20 | 20 / 20 | 20 / 20 | ≈38,800 | ≈5,500 | 20 s | 331 s |

\*first training episode where the rolling-100 mean moves ≤ 1.25 × optimum.

- Both reach 100% success everywhere; on N=200 both settle on 17 moves, one above the optimum (both seeds), so neither is perfect.
- DQN's advantage in *episodes* grows with board size (2.5× → 5× → 7×), consistent with the network sharing what it learns between squares while the table must visit every (square, action) pair. The two use different exploration schedules and budgets, which also affects these ratios.
- In *wall-clock time* tabular Q-Learning is about 16–47× cheaper at every size tested, so DQN's sample-efficiency only pays off when environment steps are expensive. Boards of up to 400 squares are still far below where a table stops fitting in memory, which is where DQN becomes necessary.

## Challenge 6 – Reward shaping (`src/reward_shaping.py`, `results/reward_shaping.json`, `figures/reward_shaping.png`)
Q-Learning, 5 seeds, same budgets as the core runs. Learning uses the variant reward; "solved/optimal" and moves are measured on the true game (reach N; BFS-optimal moves). Fourth board = the earlier N=50 board that has a positive-reward cycle.

| Reward variant | N=30 | N=50 | N=100 | Hack board (N=50) |
|---|---|---|---|---|
| spec (+100/+20/−1/−20/−10) | 5/5 optimal, conv ≈1327 eps | 5/5, ≈2528 | 5/5, ≈7120 | **0/5 (loops forever)** |
| sparse (goal only) | 5/5, ≈1325 | 5/5, ≈2724 | 5/5, ≈7175 | 5/5, ≈2841 |
| step-penalty only (−1, +100 goal) | 5/5, ≈1307 | 5/5, ≈2602 | 5/5, ≈7206 | 5/5, ≈2808 |
| spec + potential shaping (Φ=50·s/N) | 5/5, ≈1323 | 5/5, ≈2520 | 5/5, ≈7045 | **0/5** |
| spec + naive progress bonus (+0.5/square gained) | **0/5** | **0/5** | **0/5** | 0/5 |
| big ladder (+50) | **0/5** | **0/5** | **0/5** | 0/5 |

Findings:
- **Shaping did not speed up learning here.** On boards without exploitable cycles every sound variant converges within about 5% of the others. The state space is tiny and ε-greedy random exploration already reaches the goal, so there is no sparse-reward problem to fix (even "goal only" works).
- **Potential-based shaping is policy-invariant**, which is exactly what we see: same results as the spec reward, including failing on the hack board, because the loop is the optimal policy of the *original* reward.
- **Naive/large intermediate rewards create unintended behaviour**: with +0.5/square or +50/ladder the agent never finishes (0/5 on all boards) – it farms ladders and snakes for reward. Rewards for ladders and progress must stay smaller than the cost of the detour needed to farm them, or be removed.
- **The simplest fix is to reward only what you want** (goal bonus + per-step cost): optimal on all four boards, including the exploitable one.
- Caveat: only Q-Learning was tested, and no shaped variant was tried on the deep algorithms.

## Overall status
Core project (Q-Learning, SARSA, DQN, PPO, A2C × 3 boards) and all six advanced challenges are implemented and reported above. Known limits: small seed counts (2–5), a deterministic evaluation environment for the core game, the dynamic-board PPO result is single-seed, and the random-dice shield result on N=50 was an under-trained Q-Learning case.
