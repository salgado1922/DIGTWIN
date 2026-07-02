"""Experiment runner: reads experiments.yml, runs replications, writes tidy CSVs.

Output format (one row per policy x replication) is deliberately 'tidy' so the
analysis layer is pure pandas:
    experiment, scenario, policy, replication, seed, <all KPI columns>

Common Random Numbers: replication r of EVERY policy uses seed base_seed + r,
so pairwise policy comparisons within an experiment are paired comparisons.
"""
from __future__ import annotations
import time
from pathlib import Path

import pandas as pd
import yaml

from ..env.shop import simulate
from ..policies.rules import make_policy
from .config import CONFIG_DIR, load_scenarios

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data" / "results"


def build_policy(spec: dict, params: dict):
    t = spec["type"]
    if t == "rule":
        return make_policy(spec["rule"], spec.get("maintenance", "RTF"),
                           spec.get("theta", 60.0))
    if t == "composite":
        from ..optimization.ga import load_best_policy
        return load_best_policy(ROOT / spec["genome_file"])
    if t == "dqn":
        from ..optimization.dqn import load_dqn_policy
        return load_dqn_policy(ROOT / spec["model_file"], params)
    raise ValueError(f"unknown policy spec type: {t}")


def run_experiment(name: str, exp_def: dict, scenarios: dict,
                   verbose: bool = True) -> pd.DataFrame:
    params = scenarios[exp_def["scenario"]]
    n_reps = exp_def.get("n_replications", params["n_replications"])
    rows = []
    for spec in exp_def["policies"]:
        t0 = time.time()
        # DQN policies keep internal state across calls -> rebuild per replication
        for r in range(n_reps):
            policy = build_policy(spec, params)
            seed = params["base_seed"] + r
            kpis = simulate(params, policy, seed)
            rows.append({"experiment": name, "scenario": exp_def["scenario"],
                         "policy": policy.name, "replication": r, "seed": seed,
                         **kpis})
        if verbose:
            pol_name = rows[-1]["policy"]
            mean_cost = pd.DataFrame(rows[-n_reps:])["cost_per_hour"].mean()
            print(f"  [{name}] {pol_name:16s} {n_reps} reps  "
                  f"cost/h={mean_cost:8.1f}  ({time.time()-t0:.1f}s)")
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{name}.csv"
    df.to_csv(out, index=False)
    if verbose:
        print(f"  -> {out.relative_to(ROOT)}")
    return df


def run_all(only: list[str] | None = None, verbose: bool = True) -> pd.DataFrame:
    with open(CONFIG_DIR / "experiments.yml") as f:
        exps = yaml.safe_load(f)["experiments"]
    scenarios = load_scenarios()
    frames = []
    for name, exp_def in exps.items():
        if only and name not in only:
            continue
        if verbose:
            print(f"Experiment: {name} (scenario={exp_def['scenario']})")
        frames.append(run_experiment(name, exp_def, scenarios, verbose))
    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(RESULTS_DIR / "all_results.csv", index=False)
    return all_df
