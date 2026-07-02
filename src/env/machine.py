"""Machine model: processing, sequence-dependent setups, wear-based degradation,
random failures with preempt-resume semantics, and preventive/corrective maintenance.

Degradation model (documented in docs/model_description.md):
    - Each machine accumulates wear w >= 0 while processing (wear_rate per minute).
    - Failures occur according to a wear-dependent hazard: while processing,
      time-to-failure ~ Exponential(rate = base_fail_rate * (1 + fail_wear_coeff * w)).
      We resample the failure horizon each time processing (re)starts; because the
      exponential is memoryless this is statistically consistent for a fixed w and a
      standard, defensible approximation while w drifts within one operation.
    - A FAILURE triggers corrective repair (long, lognormal) and resets wear to 0.
    - PREVENTIVE maintenance (short, lognormal) can be triggered by the policy when
      the machine is idle; it also resets wear to 0.
    - Both repair types compete for a shared maintenance technician (capacity-1
      SimPy resource owned by the Shop).

Time accounting buckets: processing / setup / idle / repair / pm.
"""
from __future__ import annotations
from typing import Optional

import numpy as np


class Machine:
    STATES = ("idle", "setup", "processing", "failed", "pm")

    def __init__(self, machine_id: int, work_center: int, params: dict,
                 rng: np.random.Generator):
        self.id = machine_id
        self.work_center = work_center
        self.rng = rng

        # degradation / failure parameters
        self.wear_rate = params["wear_rate"]                # wear per processing minute
        self.base_fail_rate = params["base_fail_rate"]      # failures per minute at w=0
        self.fail_wear_coeff = params["fail_wear_coeff"]    # hazard growth with wear
        self.repair_mean = params["repair_time_mean"]       # corrective (lognormal mean)
        self.repair_cv = params["repair_time_cv"]
        self.pm_mean = params["pm_time_mean"]               # preventive (lognormal mean)
        self.pm_cv = params["pm_time_cv"]

        # dynamic state
        self.state = "idle"
        self.wear = 0.0
        self.current_family: Optional[int] = None   # last setup family (None = cold)
        self.current_job_id: Optional[int] = None
        self.state_since = 0.0

        # KPI time buckets
        self.time_in = {"idle": 0.0, "setup": 0.0, "processing": 0.0,
                        "failed": 0.0, "pm": 0.0}
        self.n_failures = 0
        self.n_pms = 0
        self.n_ops = 0

    # ---------------- state bookkeeping ----------------
    def set_state(self, new_state: str, now: float) -> None:
        """Transition state and accumulate time in the previous bucket."""
        self.time_in[self.state] += now - self.state_since
        self.state = new_state
        self.state_since = now

    def close_accounting(self, now: float) -> None:
        """Flush the open time interval at the end of a run."""
        self.time_in[self.state] += now - self.state_since
        self.state_since = now

    # ---------------- stochastic draws ----------------
    def _lognormal(self, mean: float, cv: float) -> float:
        """Lognormal sample parameterised by mean and coefficient of variation."""
        sigma2 = np.log(1.0 + cv ** 2)
        mu = np.log(mean) - 0.5 * sigma2
        return float(self.rng.lognormal(mu, np.sqrt(sigma2)))

    def sample_time_to_failure(self) -> float:
        """Exponential TTF at the current wear level (see module docstring)."""
        rate = self.base_fail_rate * (1.0 + self.fail_wear_coeff * self.wear)
        if rate <= 0:
            return float("inf")
        return float(self.rng.exponential(1.0 / rate))

    def sample_repair_time(self) -> float:
        return self._lognormal(self.repair_mean, self.repair_cv)

    def sample_pm_time(self) -> float:
        return self._lognormal(self.pm_mean, self.pm_cv)

    # ---------------- wear dynamics ----------------
    def accumulate_wear(self, processing_minutes: float) -> None:
        self.wear += self.wear_rate * processing_minutes

    def reset_wear(self) -> None:
        self.wear = 0.0

    # ---------------- utilities ----------------
    def utilization(self, horizon: float) -> float:
        return self.time_in["processing"] / horizon if horizon > 0 else 0.0

    def __repr__(self) -> str:  # pragma: no cover
        return (f"Machine(id={self.id}, wc={self.work_center}, state={self.state}, "
                f"wear={self.wear:.2f})")
