# Model Description — Flexible Job Shop Digital Twin with Joint Production & Maintenance Control

> **Data disclaimer (academic integrity).** Every parameter in this model
> (processing times, arrival rates, failure rates, repair times, costs) is
> **synthetic**, chosen in ranges typical of the flexible job-shop and joint
> production–maintenance scheduling literature. The model does **not** describe
> any real company. Section 7 explains how to substitute real industrial data.

## 1. System overview

The modeled system is a **flexible job shop (FJS)**: 9 non-identical machines
organized in 3 work centers (3 parallel machines each). Production orders
("jobs") arrive stochastically and consist of 3–5 sequential operations. Each
operation:

- must be performed at a specific work center,
- can be processed on **2–3 alternative machines** of that work center
  (routing flexibility), with machine-dependent processing times
  (per-machine speed factors in [0.85, 1.20]),
- belongs to one of 4 **setup families**; switching families on a machine
  incurs a **sequence-dependent setup time** (a 4×4 matrix; zero within a
  family; a "cold" machine pays the largest setup).

Machines **degrade with use**: wear accumulates proportionally to processing
time, and the instantaneous failure hazard grows linearly with wear. Failures
interrupt the running operation; after **corrective repair** the operation
**resumes** with its remaining processing time (preempt-resume semantics —
appropriate for processes where interrupted work is not scrapped; a
preempt-restart variant is a documented extension). **Preventive maintenance
(PM)** is roughly 4× faster than corrective repair and can be triggered by the
control policy whenever a machine goes idle. Both PM and repairs compete for a
**single shared maintenance technician** — this scarcity is deliberate: it
couples maintenance decisions across machines and makes PM *timing* a genuine
optimization problem.

## 2. Entities, resources, state

| Element | Attributes |
|---|---|
| **Job** | id, arrival time, due date, tardiness weight ∈ {1,1,1,2,5}, operation list, current operation index |
| **Operation** | setup family, eligible machines with processing times, remaining time (for resume) |
| **Machine** | work center, speed factor, state ∈ {idle, setup, processing, failed, pm}, wear level, current setup family, KPI time buckets |
| **Technician** | capacity-1 shared resource (SimPy `Resource`) |
| **Work-center queue** | jobs waiting for their next operation at that center |

Global dynamic state: queue contents, machine states + wear vector, WIP count,
technician backlog, cumulative cost.

## 3. Stochastic processes (all synthetic; times in minutes)

| Process | Model | Base value |
|---|---|---|
| Job arrivals | Poisson | mean interarrival 15 |
| Operations per job | discrete uniform | {3,…,5} |
| Base operation time | lognormal | mean 20, cv ≈ 0.15 |
| Execution noise | lognormal factor | cv 0.10, sampled once per operation |
| Due dates | arrival + U(1.8, 3.2) × total mean work | — |
| Setup times | fixed matrix, U(0.6,1.4) × 8 min off-diagonal | design-seeded |
| Time to failure | exponential with wear-dependent rate λ(w) = λ₀(1 + c·w) | λ₀ = 8·10⁻⁴/min, c = 0.04 |
| Wear accumulation | 0.15 wear/processing-min; reset to 0 by repair or PM | — |
| Corrective repair | lognormal | mean 60, cv 0.5 |
| Preventive maintenance | lognormal | mean 15, cv 0.3 |

**Failure sampling note (defense-relevant).** While processing, the time to
failure is drawn from an exponential distribution at the *current* wear level;
the draw is refreshed whenever processing (re)starts. Because the exponential
is memoryless, this is exact for constant wear and a standard, conservative
approximation while wear drifts within a single operation (wear grows by ≈3
units per 20-minute operation against a hazard scale of ~100). The resulting
process is a wear-modulated Poisson failure process.

This calibration puts the shop at ≈85–92 % machine busy time under the naive
baseline — congested enough that decisions matter, stable enough that they can
be measured.

## 4. Cost model (single scalar objective)

All three decision tiers optimize the same **cost per hour**:

```
cost = 0.05 €/job-min  × WIP (holding, accrued continuously)
     + 0.50 €/weighted-min × weighted tardiness (charged at job completion)
     + 300 €            × per failure event
     + 50 €             × per preventive maintenance
```

The GA fitness is the mean cost/hour over replications; the DQN reward between
decisions is the negative scaled cost increment — so **maximizing RL return is
literally minimizing the same objective** the GA minimizes. This alignment is
what makes the three-tier comparison fair.

## 5. Decision points and the Policy interface

The simulation is **decision-point driven**: it runs autonomously and calls a
`Policy` object at exactly three kinds of moments.

```
Event flow (per machine):

 job ready ──► ROUTING?  (several idle eligible machines)
                  │  policy.select_machine(job, machines, shop)
                  ▼
 machine idle ─► MAINTAIN?  policy.maintenance_decision(machine, shop)
                  │ no                          │ yes
                  ▼                             ▼
              DISPATCH?  (queue non-empty)   PM (technician) ─► wear:=0 ─► idle
                  │  policy.select_job(machine, jobs, shop)
                  ▼
              SETUP (if family change)
                  ▼
              PROCESSING ──failure──► REPAIR (technician) ─► wear:=0 ─► resume
                  │ done                          (remaining time preserved)
                  ▼
              next operation of job → ROUTING at next work center
              machine → idle (MAINTAIN? / DISPATCH?)
```

Any object implementing `select_job / select_machine / maintenance_decision`
controls the shop. This is the architectural keystone: static rules, the
GA-tuned composite policy, and the trained DQN agent are interchangeable
without touching the simulator.

## 6. The three decision tiers

**Tier 0 — classic rules** (`src/policies/rules.py`): FIFO, SPT, EDD, Critical
Ratio, and a setup-avoidance rule for dispatching; run-to-failure or
wear-threshold CBM for maintenance. Literature-standard baselines.

**Tier 1 — GA-tuned composite policy** (`src/policies/composite.py` +
`src/optimization/ga.py`): dispatching by a weighted priority score over five
normalized job features (processing time, slack, setup cost, waiting time,
downstream congestion), wear-aware weighted routing, and a **load-adaptive CBM
threshold** θ_eff = θ₀ + θ_load · queue-pressure. A real-coded GA (tournament
selection, BLX-α crossover, Gaussian mutation, elitism, expert warm start)
searches the 10-dimensional parameter space with **Common Random Numbers**
fitness evaluation. This *joint* tuning of scheduling and maintenance
parameters is the thesis's core contribution.

**Tier 2 — rule-selection DQN** (`src/optimization/dqn.py`): a Deep Q-Network
that, at every dispatch decision, chooses *which Tier-0 rule to apply now*
(5 actions) and, at maintenance decision points with wear above a shielding
floor, chooses maintain/skip (2 masked actions). State: 17 normalized features
(global shop state + decision-type flag + machine-local features). Vanilla DQN
with experience replay and target network, implemented from scratch in
~250 lines of PyTorch. Positioned as the exploratory tier; every learned
behaviour is human-readable because actions *are* named rules.

## 7. Verification, validation, and extension to real data

**Verification** (is the model built right?): the pytest suite checks
determinism, CRN consistency of arrival streams across policies, job
conservation, exact machine-time accounting, CBM converting failures into PMs,
and queueing monotonicity under load.

**Validation** (is it the right model?): with synthetic parameters, validation
is *face validation* — behavior matches queueing/maintenance theory
(utilization ≈ offered load; WIP explodes near saturation; CBM trades planned
for unplanned downtime). This limitation is explicit.

**Using real data**: replace in `config/base_params.yml` — arrival process
(fit from order history), processing times per operation/machine (from MES
logs), setup matrix (from changeover records), failure/repair distributions
(fit λ(w) or a Weibull from CMMS data — swapping `sample_time_to_failure` is a
one-method change in `machine.py`), and the cost coefficients (from
controlling). The decision layers are untouched by any of these substitutions.
