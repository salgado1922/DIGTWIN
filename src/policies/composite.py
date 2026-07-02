"""Tier 1 - parametric composite policy (the search space of the GA).

DISPATCH: each candidate job gets a priority score; the LOWEST score wins.
  score(j) = w_pt * pt_n            (normalized processing time on this machine)
           + w_slack * slack_n      (normalized due-date slack; negative = urgent)
           + w_setup * setup_n      (normalized setup time this job would cause)
           + w_wait * (-wait_n)     (waiting time; more waiting -> higher priority)
           + w_down * down_n        (downstream congestion of the job's next WC)
  All features are scaled to comparable magnitudes so the weights are
  interpretable ("how many minutes of processing time is one unit of slack
  worth?"). Classic rules are special cases: SPT = (1,0,0,0,0), EDD ~ slack-only.

ROUTING: weighted sum of machine workload, processing-time on that machine and
  machine wear (r_load, r_pt, r_wear) - lets the optimizer discover wear-aware
  routing (spare the worn machine).

MAINTAIN: load-adaptive wear threshold
  theta_eff = theta0 + theta_load * queue_pressure
  i.e. postpone PM when the shop is busy (queue_pressure high) if theta_load>0,
  or bring it forward if the GA finds theta_load<0 works better.

The full genome is 9 numbers: [w_pt, w_slack, w_setup, w_wait, w_down,
                               r_load, r_pt, r_wear, theta0, theta_load] -> 10.
"""
from __future__ import annotations
from typing import List

import numpy as np

from .base import Policy

GENOME_NAMES = ["w_pt", "w_slack", "w_setup", "w_wait", "w_down",
                "r_load", "r_pt", "r_wear", "theta0", "theta_load"]
# search bounds used by the GA (kept here so policy and optimizer stay in sync)
GENOME_BOUNDS = [(0.0, 3.0), (0.0, 3.0), (0.0, 3.0), (0.0, 3.0), (0.0, 3.0),
                 (0.0, 3.0), (0.0, 3.0), (0.0, 3.0), (10.0, 150.0), (-50.0, 50.0)]


class CompositePolicy(Policy):
    def __init__(self, genome, name: str = "COMPOSITE"):
        g = np.asarray(genome, dtype=float)
        assert len(g) == len(GENOME_NAMES)
        (self.w_pt, self.w_slack, self.w_setup, self.w_wait, self.w_down,
         self.r_load, self.r_pt, self.r_wear, self.theta0, self.theta_load) = g
        self.genome = g
        self.name = name

    # ------------- DISPATCH -------------
    def select_job(self, machine, candidates: List, shop):
        now = shop.env.now
        pt_ref = shop.p["op_time_mean"]

        def score(j):
            op = j.next_op
            pt_n = op.proc_times[machine.id] / pt_ref
            slack_n = np.clip(j.slack(now) / (5 * pt_ref), -3, 3)
            if machine.current_family is None:
                st = shop.cold_setup
            else:
                st = shop.setup_matrix[machine.current_family, op.family]
            setup_n = st / max(shop.p["setup_time_mean"], 1e-6)
            wait_n = np.clip((now - j.arrival_time) / (10 * pt_ref), 0, 3)
            # downstream congestion: queue length at the job's NEXT work center
            nxt = j.operations[j.current_op + 1] if j.current_op + 1 < len(j.operations) else None
            down_n = len(shop.queues[shop._wc_of(nxt)]) / 10.0 if nxt else 0.0
            return (self.w_pt * pt_n + self.w_slack * slack_n
                    + self.w_setup * setup_n - self.w_wait * wait_n
                    + self.w_down * down_n) / max(j.weight, 0.5)
        return min(candidates, key=score)

    # ------------- ROUTING -------------
    def select_machine(self, job, machines: List, shop):
        pt_ref = shop.p["op_time_mean"]
        wear_cap = shop.p["machine"]["wear_norm"]

        def score(m):
            q = sum(j.next_op.proc_times.get(m.id, 0.0)
                    for j in shop.queues[m.work_center]
                    if m.id in j.next_op.proc_times) / (5 * pt_ref)
            pt = job.next_op.proc_times[m.id] / pt_ref
            wear = m.wear / wear_cap
            return self.r_load * q + self.r_pt * pt + self.r_wear * wear
        return min(machines, key=score)

    # ------------- MAINTAIN -------------
    def maintenance_decision(self, machine, shop) -> bool:
        queue_pressure = min(len(shop.queues[machine.work_center]) / 5.0, 2.0)
        theta_eff = self.theta0 + self.theta_load * queue_pressure
        tech_backlog = len(shop.technician.queue)
        return machine.wear > theta_eff and tech_backlog < shop.technician.capacity
