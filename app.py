"""FJS-Twin Explorer - Streamlit UI on top of the existing project modules.

Run from the project root:
    streamlit run app.py

Architecture rule: this file contains ONLY UI code. All modeling, policy,
statistics, and plotting logic is imported from src/ - nothing is duplicated:

    simulation        -> src.env.shop.simulate
    policy building   -> src.experiments.runner.build_policy
    scenario presets  -> src.experiments.config.load_scenarios / deep_merge
    statistics        -> src.analysis.analyze (aggregate, paired_vs_reference)
    figures           -> src.analysis.plots (same PNGs as the thesis)

Interactive runs are written to data/results/app_run.csv, which makes them
first-class citizens of the existing analysis pipeline.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.experiments.config import load_base, load_scenarios, deep_merge   # noqa: E402
from src.experiments.runner import build_policy, RESULTS_DIR               # noqa: E402
from src.env.shop import simulate                                          # noqa: E402
from src.analysis.analyze import aggregate, paired_vs_reference, KPI_COLS  # noqa: E402
from src.analysis import plots                                             # noqa: E402

GA_FILE = ROOT / "data" / "results" / "ga_best.json"
DQN_FILE = ROOT / "data" / "trained_models" / "dqn.pt"
DQN_LOG = ROOT / "data" / "results" / "dqn_training.json"

st.set_page_config(page_title="FJS-Twin Explorer", page_icon="🏭", layout="wide")

KPI_LABELS = {
    "cost_per_hour": "Total cost / hour (objective)",
    "mean_tardiness": "Mean tardiness [min]",
    "pct_tardy": "Tardy jobs [%]",
    "mean_flow_time": "Mean flow time [min]",
    "throughput_per_hour": "Throughput [jobs/h]",
    "avg_wip": "Average WIP [jobs]",
    "n_failures": "Failures [count]",
    "n_pms": "Preventive maintenances [count]",
    "util_processing": "Processing time [%]",
    "util_failed": "Breakdown time [%]",
}

# --------------------------------------------------------------------------
# Policy catalogue (specs consumed by the EXISTING runner.build_policy)
# --------------------------------------------------------------------------
def policy_catalogue(theta: float) -> dict[str, dict]:
    cat = {
        "FIFO (naive baseline)": {"type": "rule", "rule": "FIFO"},
        "SPT": {"type": "rule", "rule": "SPT"},
        "EDD": {"type": "rule", "rule": "EDD"},
        "CR (critical ratio)": {"type": "rule", "rule": "CR"},
        "SETUP-aware": {"type": "rule", "rule": "SETUP"},
        f"SPT + CBM(θ={theta:.0f})": {"type": "rule", "rule": "SPT",
                                      "maintenance": "CBM", "theta": theta},
        f"SETUP + CBM(θ={theta:.0f})": {"type": "rule", "rule": "SETUP",
                                        "maintenance": "CBM", "theta": theta},
    }
    if GA_FILE.exists():
        cat["GA-tuned composite (Tier 1)"] = {
            "type": "composite", "genome_file": "data/results/ga_best.json"}
    if DQN_FILE.exists():
        cat["Rule-selection DQN (Tier 2)"] = {
            "type": "dqn", "model_file": "data/trained_models/dqn.pt"}
    return cat


# --------------------------------------------------------------------------
# Cached simulation (one replication) - keyed on params + policy spec + seed
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=4000)
def cached_replication(params_json: str, spec_json: str, seed: int) -> dict:
    params = json.loads(params_json)
    policy = build_policy(json.loads(spec_json), params)
    return simulate(params, policy, seed)


def run_comparison(params: dict, specs: dict[str, dict], n_reps: int) -> pd.DataFrame:
    """Run all selected policies under Common Random Numbers with a progress bar."""
    params_json = json.dumps(params, sort_keys=True)
    rows, total, k = [], len(specs) * n_reps, 0
    bar = st.progress(0.0, text="Simulating…")
    for label, spec in specs.items():
        spec_json = json.dumps(spec, sort_keys=True)
        for r in range(n_reps):
            seed = params["base_seed"] + r
            kpis = cached_replication(params_json, spec_json, seed)
            rows.append({"experiment": "app_run", "scenario": "custom",
                         "policy": label, "replication": r, "seed": seed, **kpis})
            k += 1
            bar.progress(k / total, text=f"Simulating… {label} (rep {r + 1}/{n_reps})")
    bar.empty()
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "app_run.csv", index=False)   # feeds analysis/plots
    return df


# ==========================================================================
# SIDEBAR - scenario controls
# ==========================================================================
base = load_base()
scenarios = load_scenarios()

st.sidebar.title("🏭 FJS-Twin Explorer")
st.sidebar.caption("All parameters are synthetic (literature-typical). "
                   "Sliders override the selected preset.")

preset = st.sidebar.selectbox("Scenario preset", list(scenarios.keys()),
                              help="Presets from config/scenarios.yml. "
                                   "Sliders below start from the preset values.")
pp = scenarios[preset]

st.sidebar.subheader("Demand & due dates")
iat = st.sidebar.slider("Mean job interarrival [min]", 10.0, 22.0,
                        float(pp["mean_interarrival"]), 0.5,
                        help="Lower = more load. FIFO saturates below ~13.")
dd = st.sidebar.slider("Due-date tightness (× total work)", 1.0, 4.0,
                       tuple(float(x) for x in pp["due_date_tightness"]), 0.1,
                       help="Due date = arrival + U(a,b) × total mean work.")

st.sidebar.subheader("Machine reliability")
fail_mult = st.sidebar.slider("Failure intensity ×", 0.25, 3.0,
                              float(pp["machine"]["base_fail_rate"]
                                    / base["machine"]["base_fail_rate"]), 0.25,
                              help="Multiplies the wear-dependent failure hazard.")
repair_mean = st.sidebar.slider("Corrective repair mean [min]", 20.0, 120.0,
                                float(pp["machine"]["repair_time_mean"]), 5.0)
n_tech = st.sidebar.select_slider("Maintenance technicians",
                                  options=[1, 2, 3], value=int(pp["n_technicians"]))

st.sidebar.subheader("Policies & run control")
theta = st.sidebar.slider("CBM wear threshold θ (Tier-0 CBM policies)",
                          20.0, 120.0, 60.0, 5.0)
catalogue = policy_catalogue(theta)
defaults = [n for n in catalogue
            if n.startswith(("FIFO", "SETUP + CBM", "GA-tuned", "Rule-selection"))]
chosen = st.sidebar.multiselect("Policies to compare", list(catalogue.keys()),
                                default=defaults)
n_reps = st.sidebar.slider("Replications (CRN, paired)", 3, 20, 8,
                           help="Same seeds for every policy → paired comparison.")
horizon = st.sidebar.select_slider("Horizon [simulated min]",
                                   options=[4000, 6000, 8000, 12000], value=8000)

params = deep_merge(pp, {
    "mean_interarrival": iat,
    "due_date_tightness": [dd[0], dd[1]],
    "machine": {"base_fail_rate": base["machine"]["base_fail_rate"] * fail_mult,
                "repair_time_mean": repair_mean},
    "n_technicians": n_tech,
    "horizon": float(horizon),
})

run_clicked = st.sidebar.button("▶ Run comparison", type="primary",
                                width='stretch',
                                disabled=len(chosen) < 1)

# ==========================================================================
# MAIN AREA
# ==========================================================================
tab_run, tab_stress, tab_train = st.tabs(
    ["🎛 Interactive comparison", "🌪 Stress-scenario explorer", "🧬 Optimizer training"])

# --------------------------- TAB 1: interactive run ----------------------
with tab_run:
    st.markdown("### Compare policies under your scenario")
    st.caption("All policies face **identical arrival streams and failure "
               "randomness** (Common Random Numbers), so differences are "
               "attributable to the policy - the first selected policy is the "
               "baseline for the paired deltas below.")

    if run_clicked:
        st.session_state["app_df"] = run_comparison(
            params, {n: catalogue[n] for n in chosen}, n_reps)
        st.session_state["app_baseline"] = chosen[0]

    df = st.session_state.get("app_df")
    if df is None:
        st.info("Set the scenario in the sidebar and press **Run comparison**. "
                "Repeated runs are cached, so re-exploring earlier settings is instant.")
    else:
        baseline = st.session_state["app_baseline"]
        agg = aggregate(df)

        # ---- headline metric cards: cost vs baseline (paired) ----
        st.markdown("#### Cost per hour - paired change vs "
                    f"**{baseline}**")
        pair = paired_vs_reference(df, baseline)
        cols = st.columns(len(agg))
        base_cost = agg.loc[agg.policy == baseline, "cost_per_hour_mean"].iloc[0]
        for col, (_, row) in zip(cols, agg.iterrows()):
            with col:
                if row.policy == baseline:
                    st.metric(row.policy, f"{row.cost_per_hour_mean:.0f}",
                              "baseline", delta_color="off")
                else:
                    pr = pair.loc[pair.policy == row.policy].iloc[0]
                    sig = "✓ p<0.05" if pr["p_value"] < 0.05 else "n.s."
                    st.metric(row.policy, f"{row.cost_per_hour_mean:.0f}",
                              f"{pr['pct_change']:+.1f}% ({sig})",
                              delta_color="inverse")
        st.caption(f"Baseline cost: {base_cost:.0f} /h · "
                   f"{n_reps} paired replications · horizon {horizon} min")

        # ---- distribution + KPI drilldown (reuses the thesis plot code) ----
        c1, c2 = st.columns([1.15, 1])
        with c1:
            kpi = st.selectbox("KPI for the distribution plot",
                               list(KPI_LABELS.keys()),
                               format_func=lambda k: KPI_LABELS[k])
            png = plots.plot_policy_boxplot("app_run", kpi=kpi,
                                            ylabel=KPI_LABELS[kpi])
            st.image(str(png), width='stretch')
        with c2:
            st.markdown("**Where does machine time go?**")
            png2 = plots.plot_time_buckets("app_run")
            st.image(str(png2), width='stretch')

        # ---- KPI table ----
        with st.expander("Full KPI table (mean ± 95% CI)", expanded=False):
            show = {"policy": agg.policy}
            for k in KPI_COLS:
                show[KPI_LABELS.get(k, k)] = [
                    f"{m:.1f} ± {h:.1f}"
                    for m, h in zip(agg[f"{k}_mean"], agg[f"{k}_hw95"])]
            st.dataframe(pd.DataFrame(show), width='stretch',
                         hide_index=True)
            st.download_button("Download raw replication data (CSV)",
                               df.to_csv(index=False).encode(),
                               "app_run.csv", "text/csv")

        # ---- interpretation helper ----
        best = agg.iloc[0]
        st.success(
            f"**Reading the result:** under this scenario, *{best.policy}* has the "
            f"lowest mean cost ({best.cost_per_hour_mean:.0f}/h). Check the "
            f"failures-vs-PM columns and the time-composition chart to see *why*: "
            f"policies win either by avoiding setups, prioritising urgent jobs, "
            f"or converting long breakdowns into short planned maintenance.")

# --------------------------- TAB 2: stress explorer ----------------------
with tab_stress:
    st.markdown("### Robustness of the three tiers across stress scenarios")
    stress_files = sorted(RESULTS_DIR.glob("stress_*.csv"))
    if not stress_files:
        st.warning("No stress results found. Generate them first with "
                    "`python main.py run-experiments` (uses config/experiments.yml).")
    else:
        names = [f.stem for f in stress_files]
        kpi_s = st.selectbox("KPI", list(KPI_LABELS.keys()),
                             format_func=lambda k: KPI_LABELS[k], key="stress_kpi")
        png = plots.plot_stress_tests(names, kpi=kpi_s)
        st.image(str(png), width='stretch')
        st.caption("Policies were tuned/trained on the **base** scenario only - "
                   "this figure shows out-of-design robustness. Note the "
                   "unreliable-machines scenario, where the state-dependent DQN "
                   "overtakes the fixed-parameter policies.")
        pick = st.selectbox("Inspect one scenario", names)
        sdf = pd.read_csv(RESULTS_DIR / f"{pick}.csv")
        sagg = aggregate(sdf)
        st.dataframe(sagg[["policy"] + [f"{k}_mean" for k in
                     ("cost_per_hour", "mean_tardiness", "pct_tardy",
                      "n_failures", "n_pms")]].round(1),
                     width='stretch', hide_index=True)

# --------------------------- TAB 3: training views -----------------------
with tab_train:
    st.markdown("### How the intelligent tiers were obtained")
    c1, c2 = st.columns(2)
    with c1:
        if GA_FILE.exists():
            st.image(str(plots.plot_ga_convergence()), width='stretch')
            gb = json.load(open(GA_FILE))
            st.markdown("**Best genome found (interpretable!)**")
            st.dataframe(pd.DataFrame({"parameter": gb["genome_names"],
                                       "value": [round(v, 2) for v in gb["best_genome"]]}),
                         hide_index=True, width='stretch')
        else:
            st.info("Run `python main.py optimize-ga` to produce GA results.")
    with c2:
        if DQN_LOG.exists():
            st.image(str(plots.plot_dqn_training()), width='stretch')
            st.caption("The shipped agent is the **best held-out checkpoint** "
                       "(marked by the lowest red point), not the final episode - "
                       "DQN training is non-monotonic by nature.")
        else:
            st.info("Run `python main.py train-dqn` to produce DQN results.")
