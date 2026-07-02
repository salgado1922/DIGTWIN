"""Statistical analysis of experiment results.

Produces, per experiment:
  * an aggregate table: mean +- 95% half-width (t-distribution) for every KPI
  * paired comparisons vs a reference policy exploiting Common Random Numbers
    (paired t-test on per-replication differences - much higher power than an
    unpaired test; this is THE methodological payoff of the CRN design)

Outputs CSV + a markdown table ready to paste into the thesis.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data" / "results"

KPI_COLS = ["cost_per_hour", "mean_flow_time", "mean_tardiness",
            "mean_weighted_tardiness", "pct_tardy", "throughput_per_hour",
            "avg_wip", "util_processing", "util_setup", "util_failed",
            "util_pm", "n_failures", "n_pms"]


def half_width_95(x: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    return float(stats.t.ppf(0.975, n - 1) * np.std(x, ddof=1) / np.sqrt(n))


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """mean and 95% CI half-width per policy for each KPI."""
    rows = []
    for pol, g in df.groupby("policy", sort=False):
        row = {"policy": pol, "n_reps": len(g)}
        for k in KPI_COLS:
            row[f"{k}_mean"] = g[k].mean()
            row[f"{k}_hw95"] = half_width_95(g[k].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cost_per_hour_mean").reset_index(drop=True)


def paired_vs_reference(df: pd.DataFrame, reference: str,
                        kpi: str = "cost_per_hour") -> pd.DataFrame:
    """Paired t-test of each policy vs `reference` on per-seed differences (CRN)."""
    ref = df[df.policy == reference].set_index("seed")[kpi]
    rows = []
    for pol, g in df.groupby("policy", sort=False):
        if pol == reference:
            continue
        x = g.set_index("seed")[kpi]
        common = ref.index.intersection(x.index)
        d = (x.loc[common] - ref.loc[common]).to_numpy()  # negative = improvement
        t, p = stats.ttest_1samp(d, 0.0) if len(d) > 1 else (np.nan, np.nan)
        rows.append({"policy": pol, "reference": reference, "kpi": kpi,
                     "mean_diff": float(np.mean(d)),
                     "pct_change": float(np.mean(d) / ref.loc[common].mean() * 100),
                     "hw95_diff": half_width_95(d),
                     "t_stat": float(t), "p_value": float(p)})
    return pd.DataFrame(rows).sort_values("mean_diff").reset_index(drop=True)


def markdown_table(agg: pd.DataFrame,
                   kpis=("cost_per_hour", "mean_tardiness", "pct_tardy",
                         "mean_flow_time", "avg_wip", "n_failures", "n_pms")) -> str:
    header = "| Policy | " + " | ".join(k.replace("_", " ") for k in kpis) + " |"
    sep = "|" + "---|" * (len(kpis) + 1)
    lines = [header, sep]
    for _, r in agg.iterrows():
        cells = [f"{r[f'{k}_mean']:.1f} ± {r[f'{k}_hw95']:.1f}" for k in kpis]
        lines.append(f"| {r['policy']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def analyze_experiment(name: str, reference: str | None = None,
                       verbose: bool = True) -> dict:
    df = pd.read_csv(RESULTS_DIR / f"{name}.csv")
    agg = aggregate(df)
    agg.to_csv(RESULTS_DIR / f"{name}_summary.csv", index=False)
    out = {"aggregate": agg}
    md = [f"## Experiment: {name}\n", markdown_table(agg), ""]
    if reference is None:
        reference = df.policy.iloc[0]           # first listed policy = baseline
    if reference in set(df.policy):
        cmp_df = paired_vs_reference(df, reference)
        cmp_df.to_csv(RESULTS_DIR / f"{name}_paired_vs_{reference}.csv", index=False)
        out["paired"] = cmp_df
        md.append(f"\nPaired comparison vs **{reference}** (cost/hour, CRN, "
                  f"negative = better):\n")
        for _, r in cmp_df.iterrows():
            sig = ("significant (p<0.05)" if r["p_value"] < 0.05
                   else "not significant")
            md.append(f"- {r['policy']}: {r['pct_change']:+.1f}% "
                      f"(Δ={r['mean_diff']:+.1f} ± {r['hw95_diff']:.1f}, "
                      f"p={r['p_value']:.4f}, {sig})")
    report = "\n".join(md)
    with open(RESULTS_DIR / f"{name}_report.md", "w") as f:
        f.write(report + "\n")
    if verbose:
        print(report)
    return out


def analyze_all(names: list[str], references: dict | None = None):
    references = references or {}
    return {n: analyze_experiment(n, references.get(n)) for n in names}
