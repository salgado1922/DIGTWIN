"""Thesis-ready figures (matplotlib + seaborn, 150 dpi PNG).

Every function saves to data/results/figures/ and returns the path so main.py
can list what was produced. Naming: fig_<topic>.png - reference them directly
in the thesis.
"""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data" / "results"
FIG_DIR = RESULTS_DIR / "figures"

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
PALETTE = "viridis"


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_policy_boxplot(experiment: str, kpi: str = "cost_per_hour",
                        ylabel: str = "Total cost per hour") -> Path:
    df = pd.read_csv(RESULTS_DIR / f"{experiment}.csv")
    order = df.groupby("policy")[kpi].mean().sort_values().index
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x="policy", y=kpi, order=order, palette=PALETTE,
                hue="policy", legend=False, ax=ax)
    sns.stripplot(data=df, x="policy", y=kpi, order=order, color="black",
                  size=3, alpha=0.5, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{kpi.replace('_', ' ')} by policy - {experiment} "
                 f"({df.replication.nunique()} CRN replications)")
    ax.tick_params(axis="x", rotation=20)
    return _save(fig, f"fig_{experiment}_{kpi}_boxplot.png")


def plot_kpi_bars(experiment: str,
                  kpis=("mean_tardiness", "mean_flow_time", "avg_wip",
                        "n_failures")) -> Path:
    df = pd.read_csv(RESULTS_DIR / f"{experiment}.csv")
    order = df.groupby("policy")["cost_per_hour"].mean().sort_values().index
    fig, axes = plt.subplots(1, len(kpis), figsize=(3.2 * len(kpis), 3.6),
                             sharey=False)
    for ax, k in zip(axes, kpis):
        sns.barplot(data=df, x="policy", y=k, order=order, palette=PALETTE,
                    hue="policy", legend=False, errorbar=("ci", 95), ax=ax)
        ax.set_xlabel("")
        ax.set_title(k.replace("_", " "))
        ax.tick_params(axis="x", rotation=90)
    fig.suptitle(f"KPI comparison - {experiment}", y=1.02)
    return _save(fig, f"fig_{experiment}_kpi_bars.png")


def plot_time_buckets(experiment: str) -> Path:
    """Stacked machine-time composition: where does machine time go?"""
    df = pd.read_csv(RESULTS_DIR / f"{experiment}.csv")
    cols = ["util_processing", "util_setup", "util_failed", "util_pm"]
    m = df.groupby("policy")[cols].mean()
    m["util_idle"] = 100 - m.sum(axis=1)
    m = m.loc[df.groupby("policy")["cost_per_hour"].mean().sort_values().index]
    fig, ax = plt.subplots(figsize=(7, 4))
    m.plot(kind="bar", stacked=True, ax=ax, colormap="viridis", width=0.7)
    ax.set_ylabel("% of machine time")
    ax.set_xlabel("")
    ax.set_title(f"Machine time composition - {experiment}")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.tick_params(axis="x", rotation=20)
    return _save(fig, f"fig_{experiment}_time_buckets.png")


def plot_ga_convergence(log_path=None) -> Path:
    log_path = Path(log_path) if log_path else RESULTS_DIR / "ga_best.json"
    with open(log_path) as f:
        hist = json.load(f)["history"]
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(h.generation, h.best_fitness, "o-", label="best of generation")
    ax.plot(h.generation, h.mean_fitness, "s--", alpha=0.6,
            label="population mean")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness (cost per hour)")
    ax.set_title("GA convergence")
    ax.legend()
    return _save(fig, "fig_ga_convergence.png")


def plot_dqn_training(log_path=None) -> Path:
    log_path = Path(log_path) if log_path else RESULTS_DIR / "dqn_training.json"
    with open(log_path) as f:
        h = pd.DataFrame(json.load(f))
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(h.episode, h.train_cost_per_hour, alpha=0.35,
            label="training episode cost (exploring)")
    ax.plot(h.episode, h.train_cost_per_hour.rolling(8, min_periods=1).mean(),
            lw=2, label="rolling mean (8 ep)")
    ev = h.dropna(subset=["eval_cost_per_hour"]) if "eval_cost_per_hour" in h else h.iloc[0:0]
    if len(ev):
        ax.plot(ev.episode, ev.eval_cost_per_hour, "o-", color="crimson",
                label="greedy evaluation (held-out seeds)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Cost per hour")
    ax.set_title("DQN learning curve")
    ax.legend(fontsize=8)
    return _save(fig, "fig_dqn_training.png")


def plot_stress_tests(experiments: list[str], kpi: str = "cost_per_hour") -> Path:
    """Robustness view: each tier across scenarios."""
    frames = [pd.read_csv(RESULTS_DIR / f"{e}.csv") for e in experiments]
    df = pd.concat(frames, ignore_index=True)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.pointplot(data=df, x="scenario", y=kpi, hue="policy",
                  errorbar=("ci", 95), dodge=0.3, palette=PALETTE, ax=ax)
    ax.set_ylabel(kpi.replace("_", " "))
    ax.set_xlabel("")
    ax.set_title("Robustness across stress scenarios (95% CI)")
    ax.legend(title="", fontsize=8)
    return _save(fig, f"fig_stress_{kpi}.png")


def make_all(three_tier="three_tier", baselines="baselines",
             stress=("stress_high_load", "stress_unreliable",
                     "stress_tight_dd", "stress_low_load")) -> list[Path]:
    paths = [
        plot_policy_boxplot(baselines),
        plot_policy_boxplot(three_tier),
        plot_kpi_bars(three_tier),
        plot_time_buckets(three_tier),
        plot_ga_convergence(),
        plot_dqn_training(),
        plot_stress_tests(list(stress)),
    ]
    return paths
