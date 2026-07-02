"""Command-line entry point.

Usage (from project root):
    python main.py sanity                 # 30-second health check
    python main.py optimize-ga            # Tier 1: GA over composite policy
    python main.py train-dqn              # Tier 2: train the rule-selection DQN
    python main.py run-experiments        # run everything in config/experiments.yml
    python main.py run-experiments baselines three_tier   # subset
    python main.py analyze                # stats tables + all figures
    python main.py all                    # full pipeline (GA -> DQN -> exps -> analysis)

Budgets (GA population/generations, DQN episodes) are set below; raise them for
final thesis runs, lower them for quick iteration.
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.experiments.config import load_base, load_scenarios          # noqa: E402

ROOT = Path(__file__).resolve().parent
GA_LOG = ROOT / "data" / "results" / "ga_best.json"
DQN_MODEL = ROOT / "data" / "trained_models" / "dqn.pt"
DQN_LOG = ROOT / "data" / "results" / "dqn_training.json"

# ------- computational budgets (tune for final runs) -------
GA_BUDGET = dict(pop_size=24, n_generations=20, n_eval_reps=4)
DQN_BUDGET = dict(n_episodes=80, train_horizon=4000.0, eval_every=10)


def cmd_sanity():
    from src.env.shop import simulate
    from src.policies.rules import make_policy
    p = load_base()
    t0 = time.time()
    k1 = simulate(p, make_policy("FIFO"), seed=p["base_seed"])
    k2 = simulate(p, make_policy("FIFO"), seed=p["base_seed"])
    assert k1 == k2, "seed reproducibility FAILED"
    k3 = simulate(p, make_policy("SETUP", "CBM", 60), seed=p["base_seed"])
    print(f"FIFO/RTF    : cost/h={k1['cost_per_hour']:8.1f}  "
          f"tardy={k1['pct_tardy']:.0f}%  failures={k1['n_failures']}")
    print(f"SETUP+CBM60 : cost/h={k3['cost_per_hour']:8.1f}  "
          f"tardy={k3['pct_tardy']:.0f}%  failures={k3['n_failures']}  "
          f"PMs={k3['n_pms']}")
    print(f"Reproducibility OK. Sanity finished in {time.time() - t0:.1f}s.")


def cmd_optimize_ga():
    from src.optimization.ga import GeneticOptimizer
    p = load_base()
    print(f"GA budget: {GA_BUDGET} "
          f"(~{GA_BUDGET['pop_size'] * (GA_BUDGET['n_generations'] + 1) * GA_BUDGET['n_eval_reps']} simulations)")
    res = GeneticOptimizer(p, **GA_BUDGET).run(log_path=GA_LOG)
    print("Best genome:")
    for n, v in zip(res["genome_names"], res["best_genome"]):
        print(f"  {n:12s} = {v:7.2f}")
    print(f"Best fitness (cost/h) = {res['best_fitness']:.2f}  -> {GA_LOG}")


def cmd_train_dqn():
    from src.optimization.dqn import train_dqn
    p = load_base()
    print(f"DQN budget: {DQN_BUDGET}")
    train_dqn(p, **DQN_BUDGET, model_path=DQN_MODEL, log_path=DQN_LOG)
    print(f"Model -> {DQN_MODEL}\nLog   -> {DQN_LOG}")


def cmd_run_experiments(only):
    from src.experiments.runner import run_all
    run_all(only=only or None)


def cmd_analyze():
    import yaml
    from src.analysis.analyze import analyze_all
    from src.analysis.plots import make_all
    with open(ROOT / "config" / "experiments.yml") as f:
        names = list(yaml.safe_load(f)["experiments"].keys())
    refs = {"baselines": "FIFO", "three_tier": "FIFO"}
    analyze_all(names, refs)
    print("\nFigures:")
    for path in make_all():
        print(f"  {path.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description="FJSP digital twin + AI decision layer")
    ap.add_argument("command", choices=["sanity", "optimize-ga", "train-dqn",
                                        "run-experiments", "analyze", "all"])
    ap.add_argument("names", nargs="*", help="experiment subset for run-experiments")
    args = ap.parse_args()
    if args.command == "sanity":
        cmd_sanity()
    elif args.command == "optimize-ga":
        cmd_optimize_ga()
    elif args.command == "train-dqn":
        cmd_train_dqn()
    elif args.command == "run-experiments":
        cmd_run_experiments(args.names)
    elif args.command == "analyze":
        cmd_analyze()
    elif args.command == "all":
        cmd_sanity()
        cmd_optimize_ga()
        cmd_train_dqn()
        cmd_run_experiments([])
        cmd_analyze()


if __name__ == "__main__":
    main()
