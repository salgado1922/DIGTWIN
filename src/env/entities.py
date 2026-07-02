"""Domain entities for the flexible job shop digital twin.

A Job is a sequence of Operations. Each Operation belongs to a setup family
and can be processed on a set of alternative machines (flexible routing),
possibly with machine-dependent processing times.

All times are in abstract "minutes" of simulated time.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Operation:
    """One processing step of a job.

    Attributes:
        op_id:        index of the operation within its job (0-based).
        family:       setup family id (sequence-dependent setups between families).
        proc_times:   mapping machine_id -> nominal processing time on that machine.
                      Only machines present in this dict are eligible (routing
                      flexibility).
        remaining:    remaining processing time; equals the sampled actual
                      processing time at start, decremented on preemption so a
                      failed operation RESUMES after repair (preempt-resume).
    """
    op_id: int
    family: int
    proc_times: Dict[int, float]
    remaining: Optional[float] = None  # set when processing starts

    def eligible_machines(self) -> List[int]:
        return list(self.proc_times.keys())


@dataclass
class Job:
    """A production order flowing through the shop."""
    job_id: int
    arrival_time: float
    due_date: float
    weight: float                 # tardiness weight (job priority)
    operations: List[Operation]
    current_op: int = 0           # index of next operation to process
    completion_time: Optional[float] = None
    # bookkeeping for analysis
    op_start_times: List[float] = field(default_factory=list)
    op_end_times: List[float] = field(default_factory=list)

    # ----- convenience properties used by dispatching rules -----
    @property
    def done(self) -> bool:
        return self.current_op >= len(self.operations)

    @property
    def next_op(self) -> Operation:
        return self.operations[self.current_op]

    def remaining_work(self) -> float:
        """Sum of mean processing times of all unfinished operations
        (mean over eligible machines) - the classic 'remaining work' quantity."""
        total = 0.0
        for op in self.operations[self.current_op:]:
            times = list(op.proc_times.values())
            total += sum(times) / len(times)
        return total

    def slack(self, now: float) -> float:
        """Due-date slack: time to due date minus remaining work."""
        return (self.due_date - now) - self.remaining_work()

    def flow_time(self) -> float:
        assert self.completion_time is not None
        return self.completion_time - self.arrival_time

    def tardiness(self) -> float:
        assert self.completion_time is not None
        return max(0.0, self.completion_time - self.due_date)
