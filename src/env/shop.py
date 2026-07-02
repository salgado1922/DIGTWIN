"""Flexible job shop digital twin (SimPy).

Design: DECISION-POINT-DRIVEN simulation. The model runs autonomously and, at
well-defined decision points, calls a Policy object through a fixed interface:

    1. DISPATCH  - a machine is free and jobs are queued at its work center:
                   policy.select_job(machine, candidates, shop) -> Job
    2. ROUTING   - a job arrives / becomes ready and several eligible machines
                   are idle: policy.select_machine(job, machines, shop) -> Machine
    3. MAINTAIN  - a machine has just gone idle: policy.maintenance_decision(
                   machine, shop) -> bool (start preventive maintenance now?)

Any object implementing this interface (static rule, GA-tuned composite rule,
or trained DQN agent) can control the shop - nothing else changes.

Randomness: separate NumPy Generator streams per purpose (arrivals, per-machine
failures, processing noise) spawned from one replication seed. This enables
Common Random Numbers across policies: with the same seed, every policy faces
the *same* arrival pattern and the same latent failure randomness.

The static "world design" (machine speed factors, setup matrix) is generated
from a fixed design_seed in the config, so it is identical across replications
and scenarios unless deliberately changed.
"""
from __future__ import annotations
from typing import Dict, List, Optional

import numpy as np
import simpy

from .entities import Job, Operation
from .machine import Machine


class Shop:
    def __init__(self, params: dict, policy, seed: int):
        self.p = params
        self.policy = policy
        self.env = simpy.Environment()

        # ---------- random streams (CRN-friendly) ----------
        ss = np.random.SeedSequence(seed)
        n_machines = sum(params["machines_per_wc"])
        children = ss.spawn(2 + n_machines)
        self.rng_arrivals = np.random.default_rng(children[0])
        self.rng_process = np.random.default_rng(children[1])
        machine_rngs = [np.random.default_rng(c) for c in children[2:]]

        # ---------- static world design (fixed across replications) ----------
        design_rng = np.random.default_rng(params["design_seed"])
        self.n_families = params["n_setup_families"]
        base_setup = params["setup_time_mean"]
        # sequence-dependent setup matrix; 0 on the diagonal (no family change)
        m = design_rng.uniform(0.6, 1.4, size=(self.n_families, self.n_families))
        m *= base_setup
        np.fill_diagonal(m, 0.0)
        self.setup_matrix = m
        self.cold_setup = base_setup * 1.2  # first job on a cold machine

        # machines grouped in work centers, each with a fixed speed factor
        self.machines: List[Machine] = []
        self.work_centers: List[List[Machine]] = []
        mid = 0
        for wc, count in enumerate(params["machines_per_wc"]):
            group = []
            for _ in range(count):
                mch = Machine(mid, wc, params["machine"], machine_rngs[mid])
                mch.speed = float(design_rng.uniform(*params["machine_speed_range"]))
                group.append(mch)
                self.machines.append(mch)
                mid += 1
            self.work_centers.append(group)
        self.n_wc = len(self.work_centers)

        # shared maintenance technician (scarce resource -> PM timing matters)
        self.technician = simpy.Resource(self.env, capacity=params["n_technicians"])

        # ---------- dynamic state ----------
        self.queues: List[List[Job]] = [[] for _ in range(self.n_wc)]
        self.jobs_completed: List[Job] = []
        self.jobs_in_system = 0
        self.next_job_id = 0
        self.pm_in_progress = 0

        # incremental cost tracking (for RL rewards and the GA objective)
        self.c = params["costs"]
        self.cumulative_cost = 0.0
        self._last_cost_update = 0.0

        # warmup snapshotting
        self.warmup = params["warmup"]
        self._warm_snapshot: Optional[dict] = None
        self._wip_area = 0.0            # time-integral of WIP (post-warmup)
        self._wip_last_t = 0.0

        # start processes
        self.env.process(self._job_source())
        self.env.process(self._warmup_marker())

    # ================= cost / WIP accounting =================
    def _update_cost(self):
        """Accrue holding cost since the last state change (WIP * rate * dt)."""
        now = self.env.now
        dt = now - self._last_cost_update
        if dt > 0:
            self.cumulative_cost += self.c["holding_per_job_min"] * self.jobs_in_system * dt
            if now > self.warmup:
                eff = min(dt, now - self.warmup)
                self._wip_area += self.jobs_in_system * eff
        self._last_cost_update = now

    def _change_wip(self, delta: int):
        self._update_cost()
        self.jobs_in_system += delta

    def _warmup_marker(self):
        yield self.env.timeout(self.warmup)
        self._update_cost()
        self._warm_snapshot = {
            "cost": self.cumulative_cost,
            "machine_time": {m.id: dict(m.time_in) for m in self.machines},
            "n_failures": {m.id: m.n_failures for m in self.machines},
            "n_pms": {m.id: m.n_pms for m in self.machines},
        }
        for m in self.machines:           # flush open intervals at the snapshot
            m.set_state(m.state, self.env.now)

    # ================= job generation =================
    def _sample_job(self) -> Job:
        p, rngA = self.p, self.rng_arrivals
        n_ops = int(rngA.integers(p["ops_per_job_min"], p["ops_per_job_max"] + 1))
        ops, prev_wc = [], -1
        for i in range(n_ops):
            wc = int(rngA.integers(0, self.n_wc))
            if wc == prev_wc:                      # avoid consecutive same WC
                wc = (wc + 1) % self.n_wc
            prev_wc = wc
            family = int(rngA.integers(0, self.n_families))
            base = float(rngA.lognormal(np.log(p["op_time_mean"]) - 0.5 * 0.15**2, 0.15))
            group = self.work_centers[wc]
            k = min(len(group), int(rngA.integers(p["alt_machines_min"],
                                                  p["alt_machines_max"] + 1)))
            chosen = rngA.choice(len(group), size=k, replace=False)
            proc = {group[j].id: base * group[j].speed for j in chosen}
            ops.append(Operation(op_id=i, family=family, proc_times=proc))
        total_mean = sum(sum(o.proc_times.values()) / len(o.proc_times) for o in ops)
        tight = float(rngA.uniform(*p["due_date_tightness"]))
        weight = float(rngA.choice(p["job_weights"]))
        job = Job(job_id=self.next_job_id, arrival_time=self.env.now,
                  due_date=self.env.now + tight * total_mean,
                  weight=weight, operations=ops)
        self.next_job_id += 1
        return job

    def _job_source(self):
        while True:
            yield self.env.timeout(self.rng_arrivals.exponential(self.p["mean_interarrival"]))
            job = self._sample_job()
            self._change_wip(+1)
            self._route_job(job)

    # ================= decision points =================
    def _route_job(self, job: Job):
        """Job ready for its next operation -> ROUTING decision if idle machines."""
        wc = self._wc_of(job.next_op)
        idle = [m for m in self.work_centers[wc]
                if m.state == "idle" and m.id in job.next_op.proc_times]
        if idle:
            mch = idle[0] if len(idle) == 1 else self.policy.select_machine(job, idle, self)
            self.env.process(self._run_operation(mch, job))
        else:
            self.queues[wc].append(job)

    def _machine_freed(self, machine: Machine):
        """Machine idle -> MAINTAIN decision, then DISPATCH decision."""
        machine.current_job_id = None
        machine.set_state("idle", self.env.now)
        if self.policy.maintenance_decision(machine, self):
            self.env.process(self._run_pm(machine))
            return
        wc = machine.work_center
        candidates = [j for j in self.queues[wc] if machine.id in j.next_op.proc_times]
        if candidates:
            job = (candidates[0] if len(candidates) == 1
                   else self.policy.select_job(machine, candidates, self))
            self.queues[wc].remove(job)
            self.env.process(self._run_operation(machine, job))

    def _wc_of(self, op: Operation) -> int:
        any_mid = next(iter(op.proc_times))
        return self.machines[any_mid].work_center

    # ================= SimPy processes =================
    def _run_operation(self, machine: Machine, job: Job):
        """Setup + processing with wear-dependent failures (preempt-resume)."""
        op = job.next_op
        machine.current_job_id = job.job_id
        job.op_start_times.append(self.env.now)

        # --- sequence-dependent setup (assumed failure-free) ---
        if machine.current_family is None:
            st = self.cold_setup
        else:
            st = float(self.setup_matrix[machine.current_family, op.family])
        if st > 0:
            machine.set_state("setup", self.env.now)
            yield self.env.timeout(st)
        machine.current_family = op.family

        # --- processing with random failures; job RESUMES after repair ---
        if op.remaining is None:   # mild lognormal execution noise, sampled once
            noise = float(self.rng_process.lognormal(-0.5 * 0.10**2, 0.10))
            op.remaining = op.proc_times[machine.id] * noise
        while op.remaining > 1e-9:
            machine.set_state("processing", self.env.now)
            ttf = machine.sample_time_to_failure()
            if ttf >= op.remaining:                       # finishes undisturbed
                yield self.env.timeout(op.remaining)
                machine.accumulate_wear(op.remaining)
                op.remaining = 0.0
            else:                                         # FAILURE mid-operation
                yield self.env.timeout(ttf)
                machine.accumulate_wear(ttf)
                op.remaining -= ttf
                machine.set_state("failed", self.env.now)
                machine.n_failures += 1
                self._update_cost()
                self.cumulative_cost += self.c["corrective_repair"]
                with self.technician.request() as req:    # wait for the technician
                    yield req
                    yield self.env.timeout(machine.sample_repair_time())
                machine.reset_wear()
                # loop continues: remaining processing time is preserved (resume)

        # --- operation complete ---
        machine.n_ops += 1
        job.op_end_times.append(self.env.now)
        job.current_op += 1
        if job.done:
            job.completion_time = self.env.now
            self._change_wip(-1)
            self._update_cost()
            self.cumulative_cost += (self.c["tardiness_per_wmin"]
                                     * job.weight * job.tardiness())
            self.jobs_completed.append(job)
        else:
            self._route_job(job)
        self._machine_freed(machine)

    def _run_pm(self, machine: Machine):
        machine.set_state("pm", self.env.now)
        machine.n_pms += 1
        self.pm_in_progress += 1
        self._update_cost()
        self.cumulative_cost += self.c["preventive_maintenance"]
        with self.technician.request() as req:
            yield req
            yield self.env.timeout(machine.sample_pm_time())
        machine.reset_wear()
        self.pm_in_progress -= 1
        self._machine_freed(machine)

    # ================= state features (for composite rule & DQN) =================
    FEATURE_NAMES = None  # filled lazily below

    def features(self) -> np.ndarray:
        """Compact normalized shop state (used by the composite rule and the DQN)."""
        now = self.env.now
        qlens = [len(q) for q in self.queues]
        all_q = [j for q in self.queues for j in q]
        slacks = [j.slack(now) for j in all_q] or [0.0]
        wears = [m.wear for m in self.machines]
        wear_cap = self.p["machine"]["wear_norm"]
        f = np.array([
            *[min(q / 10.0, 2.0) for q in qlens],                      # queue per WC
            min(self.jobs_in_system / 30.0, 2.0),                      # WIP
            float(np.mean([s < 0 for s in slacks])),                   # frac late-risk
            np.clip(np.mean(slacks) / 200.0, -2, 2),                   # mean slack
            float(np.mean(wears)) / wear_cap,                          # mean wear
            float(np.max(wears)) / wear_cap,                           # max wear
            self.technician.count / max(1, self.technician.capacity),  # tech busy
            min(self.pm_in_progress / 3.0, 1.0),                       # PMs running
            float(np.mean([m.state == "failed" for m in self.machines])),
        ], dtype=np.float32)
        return f

    @property
    def n_features(self) -> int:
        return len(self.features())

    # ================= run + KPIs =================
    def run(self, horizon: float) -> dict:
        self.env.run(until=horizon)
        self._update_cost()
        for m in self.machines:
            m.close_accounting(self.env.now)
        return self.kpis(horizon)

    def kpis(self, horizon: float) -> dict:
        eff = horizon - self.warmup
        done = [j for j in self.jobs_completed if j.completion_time > self.warmup]
        snap = self._warm_snapshot or {"cost": 0.0,
                                       "machine_time": {m.id: {k: 0.0 for k in m.time_in}
                                                        for m in self.machines},
                                       "n_failures": {m.id: 0 for m in self.machines},
                                       "n_pms": {m.id: 0 for m in self.machines}}
        agg = {k: 0.0 for k in ("idle", "setup", "processing", "failed", "pm")}
        for m in self.machines:
            for k in agg:
                agg[k] += m.time_in[k] - snap["machine_time"][m.id][k]
        total_mtime = sum(agg.values()) or 1.0
        flows = [j.flow_time() for j in done] or [0.0]
        tards = [j.tardiness() for j in done] or [0.0]
        wtards = [j.weight * j.tardiness() for j in done] or [0.0]
        return {
            "n_completed": len(done),
            "throughput_per_hour": len(done) / (eff / 60.0),
            "mean_flow_time": float(np.mean(flows)),
            "p90_flow_time": float(np.percentile(flows, 90)),
            "mean_tardiness": float(np.mean(tards)),
            "mean_weighted_tardiness": float(np.mean(wtards)),
            "pct_tardy": float(np.mean([t > 1e-9 for t in tards])) * 100.0,
            "avg_wip": self._wip_area / eff if eff > 0 else 0.0,
            "util_processing": agg["processing"] / total_mtime * 100.0,
            "util_setup": agg["setup"] / total_mtime * 100.0,
            "util_failed": agg["failed"] / total_mtime * 100.0,
            "util_pm": agg["pm"] / total_mtime * 100.0,
            "n_failures": sum(m.n_failures - snap["n_failures"][m.id]
                              for m in self.machines),
            "n_pms": sum(m.n_pms - snap["n_pms"][m.id] for m in self.machines),
            "total_cost": self.cumulative_cost - snap["cost"],
            "cost_per_hour": (self.cumulative_cost - snap["cost"]) / (eff / 60.0),
        }


def simulate(params: dict, policy, seed: int) -> dict:
    """Run one replication and return the KPI dict (the main entry point)."""
    shop = Shop(params, policy, seed)
    return shop.run(params["horizon"])
