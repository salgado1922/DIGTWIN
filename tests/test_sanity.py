"""Sanity tests for the digital twin. Run with:  pytest tests/ -q

These test *model validity properties*, not just code correctness - cite them
in the thesis's verification & validation section:
  1. determinism: same seed + same policy -> identical KPIs
  2. CRN: same seed -> identical arrival stream across different policies
  3. conservation: completed jobs + WIP == jobs released
  4. maintenance effect: CBM produces PMs and strictly fewer failures than RTF
  5. load monotonicity: more arrivals -> more WIP (sanity of queueing behavior)
  6. time accounting: machine time buckets sum to the elapsed horizon
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.config import load_base, deep_merge          # noqa: E402
from src.env.shop import Shop, simulate                           # noqa: E402
from src.policies.rules import make_policy                        # noqa: E402


@pytest.fixture
def params():
    p = load_base()
    p["horizon"], p["warmup"] = 3000.0, 500.0     # shorter for fast tests
    return p


def test_determinism(params):
    k1 = simulate(params, make_policy("SPT"), seed=123)
    k2 = simulate(params, make_policy("SPT"), seed=123)
    assert k1 == k2


def test_crn_same_arrivals_across_policies(params):
    """With one seed, two different policies must see the same job stream."""
    shops = []
    for rule in ("FIFO", "EDD"):
        s = Shop(params, make_policy(rule), seed=77)
        s.run(params["horizon"])
        shops.append(s)
    a, b = shops
    assert a.next_job_id == b.next_job_id                # same number released
    ja = {j.job_id: j.arrival_time for j in a.jobs_completed}
    jb = {j.job_id: j.arrival_time for j in b.jobs_completed}
    common = set(ja) & set(jb)
    assert common and all(abs(ja[i] - jb[i]) < 1e-9 for i in common)


def test_job_conservation(params):
    shop = Shop(params, make_policy("FIFO"), seed=5)
    shop.run(params["horizon"])
    in_queues = sum(len(q) for q in shop.queues)
    in_process = sum(1 for m in shop.machines if m.current_job_id is not None)
    assert len(shop.jobs_completed) + in_queues + in_process == shop.next_job_id
    assert shop.jobs_in_system == in_queues + in_process


def test_cbm_reduces_failures(params):
    k_rtf = simulate(params, make_policy("SPT", "RTF"), seed=9)
    k_cbm = simulate(params, make_policy("SPT", "CBM", theta=50), seed=9)
    assert k_cbm["n_pms"] > 0
    assert k_cbm["n_failures"] < k_rtf["n_failures"]


def test_load_monotonicity(params):
    hi = deep_merge(params, {"mean_interarrival": 12.0})
    lo = deep_merge(params, {"mean_interarrival": 20.0})
    k_hi = simulate(hi, make_policy("FIFO"), seed=3)
    k_lo = simulate(lo, make_policy("FIFO"), seed=3)
    assert k_hi["avg_wip"] > k_lo["avg_wip"]


def test_time_accounting(params):
    shop = Shop(params, make_policy("SETUP", "CBM", 60), seed=11)
    shop.run(params["horizon"])
    for m in shop.machines:
        assert sum(m.time_in.values()) == pytest.approx(params["horizon"], abs=1e-6)


def test_dqn_policy_runs(params):
    """Untrained DQN policy must still drive the shop without errors."""
    from src.optimization.dqn import DQNAgent, DQNPolicy, n_state_features
    agent = DQNAgent(n_state_features(params), seed=1)
    agent.epsilon = 1.0
    pol = DQNPolicy(agent, training=True)
    shop = Shop(params, pol, seed=42)
    shop.run(params["horizon"])
    pol.finish_episode(shop)
    assert len(agent.buffer) > 100
    assert pol.action_counts.sum() > 100
