# FJS-Twin — Flexible Job Shop Digital Twin with a Three-Tier AI Decision Layer

A discrete-event digital twin (SimPy) of a flexible job shop with stochastic
machine degradation, failures, and condition-based maintenance — controlled by
three interchangeable decision layers:

- **Tier 0** — classic dispatching rules (FIFO/SPT/EDD/CR/setup-aware) ×
  maintenance policies (run-to-failure, threshold CBM)
- **Tier 1** — a 10-parameter composite policy (dispatch + routing +
  load-adaptive CBM) tuned by a real-coded **genetic algorithm**
- **Tier 2** — a rule-selection **Double DQN** (PyTorch, from scratch) that
  learns which rule to apply and when to maintain

> All parameters are **synthetic** (literature-typical). No real company data.

## Quickstart

```bash
pip install -r requirements.txt
python main.py sanity            # ~30 s health check (reproducibility etc.)
pytest tests/ -q                 # model verification suite
```

## Interactive explorer (Streamlit)

```bash
streamlit run app.py
```

Opens a local web UI (default http://localhost:8501) to explore the model
without touching code:

- **Interactive comparison** — set demand load, due-date tightness, failure
  intensity, repair times, technician count and the CBM threshold with
  sliders; pick any mix of Tier-0 rules, the GA-tuned composite, and the
  trained DQN; press *Run comparison*. Results appear as paired
  cost-change cards vs your first-selected baseline (with significance),
  a KPI distribution boxplot, the machine-time composition chart, and a
  full CI table with CSV download. Runs use Common Random Numbers and are
  cached, so revisiting earlier settings is instant.
- **Stress-scenario explorer** — browses the results produced by
  `python main.py run-experiments` (robustness point plot for any KPI,
  per-scenario tables).
- **Optimizer training** — GA convergence + best genome, and the DQN
  learning curve with its best-checkpoint marker.

The app contains **no modeling logic**: it calls the same `simulate`,
`build_policy`, statistics, and plotting functions used by the CLI pipeline,
and heavy training budgets (GA/DQN) are deliberately not exposed — train via
`main.py`, explore via the app. Note that GA/DQN policy options appear in the
app only after their artifacts exist (`ga_best.json`, `dqn.pt`; both included
in this repo).

## Full pipeline

```bash
python main.py optimize-ga       # Tier 1: GA -> data/results/ga_best.json
python main.py train-dqn         # Tier 2: DQN -> data/trained_models/dqn.pt
python main.py run-experiments   # all experiments in config/experiments.yml
python main.py analyze           # CI tables, paired t-tests, thesis figures
# or simply:
python main.py all
```

Budgets (GA population/generations, DQN episodes) are at the top of `main.py`.
Everything is seeded and reproducible; policies are compared under **Common
Random Numbers** on hold-out seeds never used during tuning/training.

## Shipped results (base scenario, 10 CRN replications, out-of-sample)

| Policy | cost/hour | vs FIFO (paired) |
|---|---|---|
| FIFO / run-to-failure | 1163 | — |
| best static combo (SETUP + CBM θ=60) | 610 | −47.6 % (p<0.001) |
| **GA-tuned composite** | **454** | **−61.0 % (p<0.001)** |
| rule-selection DQN | 762 | −34.5 % (p<0.001) |

Stress tests (`config/scenarios.yml`): the GA policy stays best under high
load, tight due dates, and low load — while the **DQN wins when machine
reliability collapses**, a regime none of the fixed-parameter policies were
tuned for. See `data/results/*_report.md` and `data/results/figures/`.

## Repository tour

```
src/env/           digital twin (entities, machine degradation, SimPy shop)
src/policies/      Policy interface + Tier 0 + Tier 1 policy definitions
src/optimization/  GA (Tier 1) and DQN (Tier 2)
src/experiments/   config loading + experiment runner (tidy CSV output)
src/analysis/      statistics (CIs, paired t-tests) + figures
config/            base parameters, scenarios, experiment definitions
docs/              model_description.md, experiments_plan.md,
                   implementation_notes.md  <- read these for the thesis
tests/             verification suite (cite in the V&V chapter)
data/              results CSVs, reports, figures, trained model, GA log
```
