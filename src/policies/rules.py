"""Tier 0 - classic dispatching rules and simple maintenance policies.

Dispatching rules (literature standard, see e.g. Panwalkar & Iskander 1977):
  FIFO  first in first out (by shop arrival time)
  SPT   shortest processing time (of the next operation on this machine)
  EDD   earliest due date
  CR    critical ratio = (due - now) / remaining work  (smallest first)
  SETUP setup-avoidance: same-family jobs first, SPT as tiebreak

Maintenance policies:
  RTF        run to failure (never do PM)              -> the Policy default
  Threshold  condition-based: PM when wear > theta (and machine just went idle)

Any dispatching rule can be combined with any maintenance policy via
`make_policy(rule, maintenance, theta)`.
"""
from __future__ import annotations
from typing import List

from .base import Policy


# ----------------- dispatching key functions -----------------
def _fifo_key(job, machine, shop):
    return job.arrival_time


def _spt_key(job, machine, shop):
    return job.next_op.proc_times[machine.id]


def _edd_key(job, machine, shop):
    return job.due_date


def _cr_key(job, machine, shop):
    rw = max(job.remaining_work(), 1e-6)
    return (job.due_date - shop.env.now) / rw


def _setup_key(job, machine, shop):
    same = 0 if (machine.current_family == job.next_op.family) else 1
    return (same, job.next_op.proc_times[machine.id])   # SPT tiebreak


DISPATCH_KEYS = {"FIFO": _fifo_key, "SPT": _spt_key, "EDD": _edd_key,
                 "CR": _cr_key, "SETUP": _setup_key}


class RulePolicy(Policy):
    """Static dispatching rule + optional wear-threshold CBM maintenance."""

    def __init__(self, rule: str = "FIFO", maintenance: str = "RTF",
                 theta: float = 60.0):
        assert rule in DISPATCH_KEYS, f"unknown rule {rule}"
        assert maintenance in ("RTF", "CBM")
        self.rule = rule
        self.maintenance = maintenance
        self.theta = theta
        self.name = rule if maintenance == "RTF" else f"{rule}+CBM{int(theta)}"
        self._key = DISPATCH_KEYS[rule]

    def select_job(self, machine, candidates: List, shop):
        return min(candidates, key=lambda j: self._key(j, machine, shop))

    def maintenance_decision(self, machine, shop) -> bool:
        if self.maintenance == "RTF":
            return False
        # CBM: maintain when wear exceeds theta, unless the technician queue is
        # already saturated (avoid piling PMs behind a long repair backlog).
        tech_backlog = len(shop.technician.queue)
        return machine.wear > self.theta and tech_backlog < shop.technician.capacity


def make_policy(rule: str = "FIFO", maintenance: str = "RTF",
                theta: float = 60.0) -> RulePolicy:
    return RulePolicy(rule, maintenance, theta)
