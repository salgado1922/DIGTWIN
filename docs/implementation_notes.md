# Implementation Notes

## 1. Code map (what lives where, in dependency order)

| Path | Responsibility |
|---|---|
| `src/env/entities.py` | `Job`, `Operation` dataclasses + rule-relevant properties (slack, remaining work) |
| `src/env/machine.py` | Machine state machine, wear dynamics, failure/repair/PM sampling, time-bucket accounting |
| `src/env/shop.py` | The digital twin: SimPy processes, the 3 decision points, cost tracking, KPIs, `simulate()` |
| `src/policies/base.py` | The `Policy` interface (the contract everything plugs into) |
| `src/policies/rules.py` | Tier 0: FIFO/SPT/EDD/CR/SETUP × RTF/CBM |
| `src/policies/composite.py` | Tier 1 policy: the 10-parameter genome, bounds, scoring |
| `src/optimization/ga.py` | Real-coded GA (tournament, BLX-α, mutation, elitism, expert warm start) |
| `src/optimization/dqn.py` | Tier 2: replay buffer, Q-network, Double-DQN agent, `DQNPolicy`, training loop |
| `src/experiments/config.py` | YAML loading + scenario deep-merge |
| `src/experiments/runner.py` | Runs experiments.yml → tidy CSVs (CRN seeds) |
| `src/analysis/analyze.py` | CI tables, paired t-tests, markdown reports |
| `src/analysis/plots.py` | All thesis figures |
| `tests/test_sanity.py` | Model verification suite (cite in the V&V chapter) |
| `main.py` | CLI: sanity / optimize-ga / train-dqn / run-experiments / analyze / all |

## 2. The three hardest parts, explained for the defense

### 2.1 Failure interruption with resume (`shop.py::_run_operation`)
Rather than SimPy's `Interrupt` mechanism, processing is a **loop over failure
horizons**: draw a time-to-failure at the current wear; if it exceeds the
remaining processing time the operation finishes, otherwise the machine
processes until the failure, `op.remaining` is decremented, the repair happens
(waiting for the shared technician), wear resets, and the loop continues with
the preserved remainder. This is easier to verify than interrupt handling and
makes preempt-resume semantics explicit in ~15 lines. The exponential TTF is
resampled per (re)start — exact for constant wear (memorylessness), a standard
approximation for the small wear drift within one operation.

### 2.2 Common Random Numbers (`shop.py::__init__`, `runner.py`)
Each replication seed spawns **separate substreams** (arrivals, process noise,
one per machine) via `numpy SeedSequence.spawn`. Consequence: two different
policies at the same seed face the same job arrivals and the same latent
failure randomness *per machine* — verified by `test_crn_same_arrivals_across_
policies`. This makes all policy comparisons **paired**, which is why the
paired t-tests in the analysis have such tight confidence intervals despite
only 10 replications. (Caveat to state honestly: failure draws are only
partially synchronized, since a policy that loads a machine differently
consumes its failure stream differently; arrival synchronization alone already
captures most of the variance reduction.)

### 2.3 The DQN and its two engineering fixes (`dqn.py`)
The training history preserved in this repo is itself a finding:

1. **Unshaped reward → no maintenance.** With the raw cost signal the agent
   converged to skipping PM (24 PMs vs 82 failures): PM's cost is immediate,
   the avoided failure is dozens of decisions away. Fix: **potential-based
   reward shaping** with Φ(s) = −1.5·Σwear. Ng, Harada & Russell (1999) prove
   PBRS leaves the optimal policy unchanged; it merely moves the credit for
   wear reduction to the moment it happens. After shaping: ~77 PMs, failures
   down to ~64.
2. **Non-monotonic training → best-checkpoint selection.** DQN evaluation
   cost oscillated (see `fig_dqn_training.png`); the shipped model is the
   checkpoint with the best held-out evaluation (standard early-stopping
   model selection). Stabilizers also applied: Double-DQN targets, lr 3·10⁻⁴,
   gradient step every 4 decisions, reward clipping at ±5, target sync every
   1000 steps.

## 3. Plain-language RL explainer (read this before the defense)

**The problem RL solves here.** At every decision point the shop is in some
*state* (queues, wear, urgency). We want a function that maps state → action
such that long-run cost is minimal. We can't enumerate states (they're
continuous), so we *learn* the mapping from simulated experience.

**Q-values.** Q(s, a) = "if I'm in state s, take action a, and behave
sensibly afterwards, how much (discounted) reward will I collect?" If we knew
Q exactly, the optimal policy is trivial: always take argmax_a Q(s, a).

**The neural network.** Q is approximated by a small MLP (17 inputs → 64 → 64
→ 7 outputs, one per action). Training data: the agent's own experience.

**The update (the only equation you must own).** After experiencing
(s, a, r, s′), the network is nudged so that
Q(s,a) ≈ r + γ · max_a′ Q_target(s′, a′) — "value of now = immediate reward
plus discounted value of the best continuation." γ = 0.995 per decision.

**The supporting cast, each with a one-line justification:**
- *ε-greedy exploration:* act randomly with probability ε (decayed 1→0.05) so
  the agent discovers actions it wouldn't otherwise try.
- *Replay buffer:* store experiences and train on random mini-batches, because
  consecutive decisions are highly correlated and neural nets need i.i.d.-ish
  batches.
- *Target network:* a slowly-updated copy of Q used on the right-hand side of
  the update; without it, the target chases itself and diverges.
- *Double DQN:* the online network *selects* a′, the target network *values*
  it — counteracts max-operator overestimation bias.
- *Action masking:* dispatch actions are invalid at maintenance decisions and
  vice versa; masked actions get Q = −∞ at selection and in targets.
- *Action shielding:* PM below wear 25 is auto-skipped (obviously wasteful),
  removing trivial decisions from the learning problem.

**Why rule selection instead of picking jobs directly?** Picking jobs means a
variable-size action space and an enormous exploration problem. Picking *which
classic rule to apply now* gives 5+2 fixed actions, converges within ~100
episodes on a laptop, and every learned behaviour is readable — the trained
agent mixes Critical Ratio (urgency) with the setup-avoidance rule and
maintains at ~4 % of shielded opportunities.

## 4. Likely defense questions and honest answers

- *"Why is the GA better than the RL agent?"* — The GA searches a
  well-designed 10-dimensional parametric family with ~900 full simulations of
  exact fitness evaluation; the DQN must learn a general state→action mapping
  from noisy incremental rewards under function approximation. With this
  budget the structured search wins on the tuning scenario — but note the DQN
  **wins on the unreliable-machines stress test** (state-dependence pays when
  conditions leave the tuning envelope). That asymmetry is the most
  interesting empirical result of the study.
- *"Is the comparison fair?"* — Same simulator, same cost function, same CRN
  hold-out seeds never used during optimization/training, replication counts
  equal. Budgets differ in kind (simulations vs episodes); both are reported.
- *"Why vanilla/Double DQN and not PPO?"* — Simplest defensible deep RL
  method; every component individually justifiable; PPO's machinery (policy
  gradients, GAE, clipping) adds explanation burden without a clear payoff at
  this scale.
- *"Is reward shaping cheating?"* — No: potential-based shaping is
  policy-invariant (Ng et al. 1999), and all reported KPIs are true unshaped
  costs.
- *"Why lognormal repair times / exponential TTF?"* — Standard choices in the
  maintenance literature; both isolated behind `Machine.sample_*` methods so a
  Weibull (or empirically fitted) alternative is a one-method change.

## 5. Extending to real industrial data / an SME case

1. **Arrivals & mix:** fit interarrival distribution and operation routings
   from order history / MES; replace `_sample_job` or drive it from a CSV
   order book (add a `JobReader` beside `_job_source`).
2. **Times:** processing per (operation, machine) and the setup matrix from
   MES/changeover logs → `base_params.yml`.
3. **Reliability:** fit failure and repair distributions from CMMS work
   orders → override `sample_time_to_failure` / `sample_repair_time`.
4. **Costs:** holding, tardiness penalties, maintenance costs from
   controlling → `costs:` block. Then rerun `main.py all` unchanged — the
   decision layers are data-agnostic.

## 6. Known limitations / future work

- Single design seed (one setup matrix, one speed-factor draw) — replicate
  the study across worlds.
- Wear model is linear-in-processing-time with full reset; condition
  *monitoring noise* (partial observability) is a natural extension and would
  favor learning approaches.
- DQN budget modest; longer training, prioritized replay, or retuning per
  scenario are obvious next steps.
- The technician is a single resource; crew scheduling is untouched.
- No transport times between work centers (add a delay in `_route_job`).
