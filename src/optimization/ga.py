"""Tier 1 - real-coded Genetic Algorithm over the CompositePolicy genome.

Simulation-optimization loop:
    genome (10 real numbers) -> CompositePolicy -> R simulation replications
    -> fitness = mean cost_per_hour  (lower is better)

Design choices (documented for the thesis):
  * COMMON RANDOM NUMBERS: every genome in every generation is evaluated on the
    SAME set of seeds, so fitness differences reflect the policy, not luck.
  * Tournament selection (size 3), blend (BLX-alpha) crossover, Gaussian
    mutation with per-gene sigma proportional to the search range, elitism (2).
  * The initial population is seeded with a few "expert" genomes corresponding
    to classic rules (SPT-like, EDD-like) so the GA never does worse than a
    sensible baseline and converges faster - a standard warm-start technique.

Everything is plain NumPy; no external GA library (defensibility by design).
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import numpy as np

from ..env.shop import simulate
from ..policies.composite import CompositePolicy, GENOME_BOUNDS, GENOME_NAMES


def evaluate_genome(genome, params: dict, seeds) -> float:
    """Fitness = mean cost/hour over the CRN seed set (lower = better)."""
    pol = CompositePolicy(genome)
    return float(np.mean([simulate(params, pol, s)["cost_per_hour"] for s in seeds]))


def _expert_genomes() -> list:
    """Warm-start individuals mimicking classic rules (weights, routing, CBM)."""
    #        w_pt w_sl w_se w_wa w_dn  r_l  r_pt r_we theta0 theta_load
    spt   = [2.0, 0.2, 0.5, 0.2, 0.0, 1.0, 1.0, 0.5, 60.0, 0.0]
    edd   = [0.2, 2.0, 0.2, 0.2, 0.0, 1.0, 0.5, 0.5, 60.0, 0.0]
    setup = [1.0, 0.5, 2.0, 0.3, 0.2, 1.5, 0.5, 1.0, 50.0, 10.0]
    return [spt, edd, setup]


class GeneticOptimizer:
    def __init__(self, params: dict, pop_size: int = 24, n_generations: int = 20,
                 n_eval_reps: int = 4, seed: int = 7, elite: int = 2,
                 p_crossover: float = 0.9, p_mutation: float = 0.25,
                 blx_alpha: float = 0.3):
        self.params = params
        self.pop_size = pop_size
        self.n_gen = n_generations
        self.elite = elite
        self.p_cx = p_crossover
        self.p_mut = p_mutation
        self.alpha = blx_alpha
        self.rng = np.random.default_rng(seed)
        self.bounds = np.array(GENOME_BOUNDS)
        # CRN seed set used for ALL fitness evaluations
        self.eval_seeds = [params["base_seed"] + 500 + r for r in range(n_eval_reps)]
        self.history: list[dict] = []

    # ---------------- GA operators ----------------
    def _random_genome(self):
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return self.rng.uniform(lo, hi)

    def _init_population(self):
        pop = [np.array(g, dtype=float) for g in _expert_genomes()]
        while len(pop) < self.pop_size:
            pop.append(self._random_genome())
        return pop

    def _tournament(self, fits, k: int = 3) -> int:
        idx = self.rng.integers(0, len(fits), size=k)
        return int(idx[np.argmin(fits[idx])])       # minimize

    def _crossover(self, a, b):
        """BLX-alpha: children sampled in the blended interval around parents."""
        lo = np.minimum(a, b) - self.alpha * np.abs(a - b)
        hi = np.maximum(a, b) + self.alpha * np.abs(a - b)
        c1 = self.rng.uniform(lo, hi)
        c2 = self.rng.uniform(lo, hi)
        return self._clip(c1), self._clip(c2)

    def _mutate(self, g):
        g = g.copy()
        span = self.bounds[:, 1] - self.bounds[:, 0]
        mask = self.rng.random(len(g)) < self.p_mut
        g[mask] += self.rng.normal(0, 0.12 * span[mask])
        return self._clip(g)

    def _clip(self, g):
        return np.clip(g, self.bounds[:, 0], self.bounds[:, 1])

    # ---------------- main loop ----------------
    def run(self, log_path: str | Path | None = None, verbose: bool = True):
        pop = self._init_population()
        fits = np.array([evaluate_genome(g, self.params, self.eval_seeds)
                         for g in pop])
        for gen in range(self.n_gen):
            t0 = time.time()
            order = np.argsort(fits)
            new_pop = [pop[i].copy() for i in order[: self.elite]]   # elitism
            while len(new_pop) < self.pop_size:
                pa, pb = pop[self._tournament(fits)], pop[self._tournament(fits)]
                if self.rng.random() < self.p_cx:
                    c1, c2 = self._crossover(pa, pb)
                else:
                    c1, c2 = pa.copy(), pb.copy()
                new_pop.append(self._mutate(c1))
                if len(new_pop) < self.pop_size:
                    new_pop.append(self._mutate(c2))
            pop = new_pop
            fits = np.array([evaluate_genome(g, self.params, self.eval_seeds)
                             for g in pop])
            best = int(np.argmin(fits))
            rec = {"generation": gen, "best_fitness": float(fits[best]),
                   "mean_fitness": float(np.mean(fits)),
                   "best_genome": pop[best].tolist(),
                   "wall_seconds": round(time.time() - t0, 1)}
            self.history.append(rec)
            if verbose:
                print(f"[GA] gen {gen:02d}  best={rec['best_fitness']:8.2f}  "
                      f"mean={rec['mean_fitness']:8.2f}  ({rec['wall_seconds']}s)")
        best = int(np.argmin(fits))
        result = {"best_genome": pop[best].tolist(),
                  "best_fitness": float(fits[best]),
                  "genome_names": GENOME_NAMES,
                  "history": self.history}
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "w") as f:
                json.dump(result, f, indent=2)
        return result


def load_best_policy(path: str | Path) -> CompositePolicy:
    with open(path) as f:
        res = json.load(f)
    return CompositePolicy(res["best_genome"], name="GA-BEST")
