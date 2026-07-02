# Experiments Plan

## Objective

Quantify the value of increasingly intelligent decision layers on the same
digital twin, under identical stochastic conditions (Common Random Numbers),
against a single scalar objective (cost per hour) and a panel of operational
KPIs.

## KPIs (collected after a 1,000-minute warmup, per replication)

| KPI | Definition |
|---|---|
| `cost_per_hour` | primary objective (holding + weighted tardiness + repair + PM costs) |
| `throughput_per_hour` | completed jobs per hour |
| `mean_flow_time`, `p90_flow_time` | job time in system |
| `mean_tardiness`, `mean_weighted_tardiness`, `pct_tardy` | due-date performance |
| `avg_wip` | time-average jobs in system |
| `util_processing/setup/failed/pm` | machine time composition (%) |
| `n_failures`, `n_pms` | maintenance events |

## Experimental design

- **Replications:** 10 per policy per scenario, horizon 8,000 min, warmup 1,000 min.
- **Common Random Numbers:** replication *r* of every policy uses seed
  `base_seed + r` → identical arrival streams and latent failure randomness →
  policy comparisons are **paired**.
- **Statistics:** mean ± 95 % CI (t-distribution) per KPI; **paired t-tests**
  on per-seed cost differences vs. a reference policy. Pairing via CRN gives
  far higher statistical power than independent runs — a key methodological
  point for the thesis.
- **Hold-out discipline:** the GA optimizes on seeds `base_seed+500…503` and
  the DQN evaluates during training on `base_seed+900…902`; **final
  experiments use seeds `base_seed+0…9`**, never seen during optimization.
  Tuned policies are therefore evaluated out-of-sample.

## Experiments and hypotheses

**E1 — `baselines`** (base scenario): 5 dispatching rules × RTF, plus the two
best rules × CBM(θ=60).
*H1a:* dispatching rules differ significantly in cost (SPT/SETUP < FIFO).
*H1b:* adding threshold CBM reduces cost for any dispatching rule, by
converting long corrective repairs into short planned PMs.

**E2 — `three_tier`** (base scenario, headline result): FIFO/RTF (naive),
best static combo (SETUP+CBM60), GA-tuned composite, trained DQN.
*H2a:* GA-tuned composite < best static combo (value of joint parametric
tuning). *H2b:* DQN ≤ best static combo (value of state-dependent rule
switching); whether DQN beats the GA is an open empirical question and either
outcome is a legitimate thesis finding.

**E3 — stress tests** (`stress_high_load`, `stress_unreliable`,
`stress_tight_dd`, `stress_low_load`): the three tiers under off-design
conditions, **without retuning**.
*H3:* policies tuned on the base scenario retain (part of) their advantage
off-design; degradation of the tuned policies measures their **robustness**
— arguably the most industrially relevant question in the thesis.

## Computational budgets

| Stage | Budget | ≈ simulations |
|---|---|---|
| GA (Tier 1) | pop 24 × 21 generations × 4 CRN reps | ~2,000 |
| DQN (Tier 2) | 80 episodes × 4,000 min + periodic 3-seed evals | ~100 |
| Final experiments | 6 experiments, 10 reps each | ~220 |

Budgets are set in `main.py`; for final thesis runs they can be raised
(e.g. GA 40×40×5, DQN 300 episodes) — results shipped here use the budgets
above and already show clear separation.

## Threats to validity (state these in the thesis)

- Synthetic parameters → conclusions are about the *method*, not any factory.
- Single design seed → the setup matrix / speed factors are one draw of a
  "world"; replicating the whole study across design seeds is listed as
  future work.
- DQN results depend on training seed and budget; report them as one trained
  agent's performance, not as the ceiling of RL.
