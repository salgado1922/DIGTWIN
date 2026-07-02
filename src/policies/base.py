"""Common Policy interface - the contract between the digital twin and any
decision logic (static rule, GA-tuned composite, or trained DQN agent).

The three methods correspond to the three decision points in Shop:
  select_job          DISPATCH: pick one of the candidate jobs for this machine
  select_machine      ROUTING : pick one of the idle eligible machines for a job
  maintenance_decision MAINTAIN: start preventive maintenance on an idle machine?
"""
from __future__ import annotations
from typing import List


class Policy:
    name = "abstract"

    # --- DISPATCH: candidates is non-empty and all eligible on `machine` ---
    def select_job(self, machine, candidates: List, shop):
        raise NotImplementedError

    # --- ROUTING: default = least total expected workload in queue + wear tiebreak
    def select_machine(self, job, machines: List, shop):
        def load(m):
            wc = m.work_center
            q = sum(j.next_op.proc_times.get(m.id, 0.0) for j in shop.queues[wc]
                    if m.id in j.next_op.proc_times)
            return (q, m.wear, job.next_op.proc_times[m.id])
        return min(machines, key=load)

    # --- MAINTAIN: default = never (run-to-failure) ---
    def maintenance_decision(self, machine, shop) -> bool:
        return False
