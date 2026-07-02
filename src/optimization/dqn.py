"""Tier 2 - rule-selection Deep Q-Network (hyper-heuristic RL).

WHY RULE SELECTION (important for the thesis defense):
Instead of letting the agent pick individual jobs (an action space that changes
size every decision and needs thousands of training hours), the agent picks
WHICH CLASSIC DISPATCHING RULE to apply *right now*, plus a maintain/skip
choice at maintenance decision points. This keeps the action space tiny (7),
makes every learned behaviour human-readable ("under high load it switches from
SPT to the setup-avoidance rule"), and is an established approach in the
dynamic-scheduling literature (RL hyper-heuristics).

MDP formulation (semi-MDP approximation, documented simplification):
  state   s_t : 17 normalized features = global shop state (12)
                + decision-type flag (1) + machine-local features (4)
  action  a_t : 0..4 -> apply {FIFO,SPT,EDD,CR,SETUP} to this dispatch decision
                5    -> SKIP preventive maintenance
                6    -> START preventive maintenance
                (invalid actions masked to -inf at both action selection and
                 target computation)
  reward  r_t : -(cost accrued between decision t and t+1) / reward_scale
                -> maximizing return == minimizing total shop cost
  gamma       : 0.99 per DECISION STEP (not per minute) - a standard
                simplification when decision epochs are frequent and roughly
                evenly spaced.

Algorithm: vanilla DQN (Mnih et al. 2015) with experience replay and a target
network - deliberately the simplest defensible deep RL algorithm. ~250 lines,
no RL library.

ACTION SHIELDING: maintenance decisions are only delegated to the agent when
machine wear exceeds `pm_min_wear`; below that PM is auto-skipped (obviously
wasteful). Shielding trivial decisions away is standard practice and speeds
learning substantially.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..env.shop import Shop
from ..policies.base import Policy
from ..policies.rules import DISPATCH_KEYS

RULES = ["FIFO", "SPT", "EDD", "CR", "SETUP"]
N_ACTIONS = len(RULES) + 2          # + {skip PM, do PM}
A_SKIP, A_PM = 5, 6
PM_MIN_WEAR = 25.0                  # action shielding threshold


# ============================ components ============================
class QNetwork(nn.Module):
    def __init__(self, n_features: int, n_actions: int = N_ACTIONS, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int, n_features: int):
        self.cap = capacity
        self.s = np.zeros((capacity, n_features), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, n_features), np.float32)
        self.mask2 = np.zeros((capacity, N_ACTIONS), bool)   # valid actions in s2
        self.done = np.zeros(capacity, np.float32)
        self.idx, self.full = 0, False

    def push(self, s, a, r, s2, mask2, done):
        i = self.idx
        self.s[i], self.a[i], self.r[i] = s, a, r
        self.s2[i], self.mask2[i], self.done[i] = s2, mask2, done
        self.idx = (i + 1) % self.cap
        self.full = self.full or self.idx == 0

    def __len__(self):
        return self.cap if self.full else self.idx

    def sample(self, batch: int, rng: np.random.Generator):
        j = rng.integers(0, len(self), size=batch)
        t = torch.as_tensor
        return (t(self.s[j]), t(self.a[j]), t(self.r[j]),
                t(self.s2[j]), t(self.mask2[j]), t(self.done[j]))


class DQNAgent:
    def __init__(self, n_features: int, lr: float = 3e-4, gamma: float = 0.995,
                 buffer_size: int = 100_000, batch_size: int = 64,
                 target_update_every: int = 1000, learn_every: int = 4,
                 seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.gamma, self.batch = gamma, batch_size
        self.q = QNetwork(n_features)
        self.q_target = QNetwork(n_features)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, n_features)
        self.target_every = target_update_every
        self.learn_every = learn_every
        self._call_count = 0
        self.learn_steps = 0
        self.epsilon = 1.0

    def act(self, state: np.ndarray, valid_mask: np.ndarray, greedy=False) -> int:
        valid = np.flatnonzero(valid_mask)
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid))
        with torch.no_grad():
            qv = self.q(torch.as_tensor(state).unsqueeze(0)).squeeze(0).numpy()
        qv[~valid_mask] = -np.inf
        return int(np.argmax(qv))

    def learn(self):
        self._call_count += 1
        if (len(self.buffer) < 5000
                or self._call_count % self.learn_every != 0):
            return None
        s, a, r, s2, mask2, done = self.buffer.sample(self.batch, self.rng)
        r = torch.clamp(r, -5.0, 5.0)              # tame lumpy failure costs
        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # Double DQN: online net SELECTS the next action, target net VALUES it
            q2_online = self.q(s2)
            q2_online[~mask2] = -1e9
            a2 = q2_online.argmax(dim=1, keepdim=True)
            q2 = self.q_target(s2).gather(1, a2).squeeze(1)
            target = r + self.gamma * (1 - done) * q2
        loss = nn.functional.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.learn_steps += 1
        if self.learn_steps % self.target_every == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.q.state_dict(), path)

    def load(self, path):
        self.q.load_state_dict(torch.load(path, weights_only=True))
        self.q_target.load_state_dict(self.q.state_dict())


# ============================ policy wrapper ============================
DISPATCH_MASK = np.array([1, 1, 1, 1, 1, 0, 0], bool)
MAINTAIN_MASK = np.array([0, 0, 0, 0, 0, 1, 1], bool)


class DQNPolicy(Policy):
    """Presents the agent to the Shop through the standard Policy interface.

    In training mode it also records (s, a, r, s') transitions: the reward for
    decision t is the (negative, scaled) cost accrued until decision t+1 -
    computed lazily when the NEXT decision arrives.
    """
    # Potential-based reward shaping (Ng, Harada & Russell 1999):
    #   r' = r + gamma * PHI(s') - PHI(s),   PHI(s) = -WEAR_POTENTIAL * sum(wear)
    # This provably leaves the optimal policy unchanged while giving actions
    # that reset wear (PM) an IMMEDIATE positive signal - without it, the DQN
    # learns to skip maintenance because PM's cost is instant but the avoided
    # failure is dozens of decisions away (verified empirically in this
    # project: an unshaped agent converged to 24 PMs / 82 failures).
    # WEAR_POTENTIAL is in cost units per wear unit, roughly the marginal
    # expected failure+disruption cost of carrying one wear unit forward.
    WEAR_POTENTIAL = 1.5

    def __init__(self, agent: DQNAgent, training: bool = False,
                 reward_scale: float = 100.0, greedy: bool = True):
        self.agent = agent
        self.training = training
        self.greedy = greedy and not training
        self.reward_scale = reward_scale
        self.name = "DQN"
        self._pending = None            # (state, action, phi) awaiting reward
        self._last_cost = 0.0
        self.action_counts = np.zeros(N_ACTIONS, int)

    def _phi(self, shop: Shop) -> float:
        total_wear = sum(m.wear for m in shop.machines)
        return -self.WEAR_POTENTIAL * total_wear / self.reward_scale

    # ---- state construction ----
    @staticmethod
    def build_state(shop: Shop, machine, is_maintain: bool) -> np.ndarray:
        wc = machine.work_center
        elig_q = len(shop.queues[wc])
        same_fam = any(j.next_op.family == machine.current_family
                       for j in shop.queues[wc]) if machine.current_family is not None else False
        local = np.array([
            1.0 if is_maintain else 0.0,
            machine.wear / shop.p["machine"]["wear_norm"],
            min(elig_q / 10.0, 2.0),
            1.0 if same_fam else 0.0,
            min(len(shop.technician.queue) / 2.0, 1.0),
        ], dtype=np.float32)
        return np.concatenate([shop.features(), local])

    # ---- transition recording (training only) ----
    def _record(self, shop: Shop, new_state, new_mask):
        if self.training and self._pending is not None:
            s, a, phi_s = self._pending
            phi_s2 = self._phi(shop)
            r = (-(shop.cumulative_cost - self._last_cost) / self.reward_scale
                 + self.agent.gamma * phi_s2 - phi_s)          # PBRS
            self.agent.buffer.push(s, a, r, new_state, new_mask, 0.0)
            self.agent.learn()
        self._last_cost = shop.cumulative_cost
        self._pending = None

    def finish_episode(self, shop: Shop):
        """Flush the last pending transition as terminal (PHI(terminal)=0)."""
        if self.training and self._pending is not None:
            s, a, phi_s = self._pending
            r = (-(shop.cumulative_cost - self._last_cost) / self.reward_scale
                 - phi_s)
            self.agent.buffer.push(s, a, r, s, DISPATCH_MASK, 1.0)
            self.agent.learn()
        self._pending = None

    # ---- Policy interface ----
    def select_job(self, machine, candidates, shop):
        state = self.build_state(shop, machine, is_maintain=False)
        self._record(shop, state, DISPATCH_MASK)
        a = self.agent.act(state, DISPATCH_MASK, greedy=self.greedy)
        self.action_counts[a] += 1
        if self.training:
            self._pending = (state, a, self._phi(shop))
        key = DISPATCH_KEYS[RULES[a]]
        return min(candidates, key=lambda j: key(j, machine, shop))

    def maintenance_decision(self, machine, shop) -> bool:
        if machine.wear < PM_MIN_WEAR:              # action shielding
            return False
        state = self.build_state(shop, machine, is_maintain=True)
        self._record(shop, state, MAINTAIN_MASK)
        a = self.agent.act(state, MAINTAIN_MASK, greedy=self.greedy)
        self.action_counts[a] += 1
        if self.training:
            self._pending = (state, a, self._phi(shop))
        return a == A_PM


# ============================ training ============================
def n_state_features(params: dict) -> int:
    """12 global shop features + 5 local features (see build_state)."""
    probe = Shop(params, Policy(), seed=0)
    return probe.n_features + 5


def train_dqn(params: dict, n_episodes: int = 60, train_horizon: float = 4000.0,
              eval_every: int = 10, eval_seeds=None, seed: int = 0,
              model_path=None, log_path=None, verbose=True):
    """Train on shortened episodes with varying seeds; periodically evaluate
    greedily on a held-out CRN seed set. Returns training history."""
    import copy
    from ..env.shop import simulate

    tp = copy.deepcopy(params)
    tp["horizon"] = train_horizon
    tp["warmup"] = min(params["warmup"], 500.0)

    agent = DQNAgent(n_state_features(params), seed=seed)
    eval_seeds = eval_seeds or [params["base_seed"] + 900 + r for r in range(3)]
    history, eps_end, eps_decay_eps = [], 0.05, int(n_episodes * 0.7)
    best_eval, best_state = float("inf"), None

    for ep in range(n_episodes):
        agent.epsilon = max(eps_end, 1.0 - ep / max(eps_decay_eps, 1))
        pol = DQNPolicy(agent, training=True)
        shop = Shop(tp, pol, seed=params["base_seed"] + 2000 + ep)
        shop.run(tp["horizon"])
        pol.finish_episode(shop)

        rec = {"episode": ep, "epsilon": round(agent.epsilon, 3),
               "train_cost_per_hour": shop.kpis(tp["horizon"])["cost_per_hour"]}
        if (ep + 1) % eval_every == 0 or ep == n_episodes - 1:
            gp = DQNPolicy(agent, training=False, greedy=True)
            costs = [simulate(params, gp, s)["cost_per_hour"] for s in eval_seeds]
            rec["eval_cost_per_hour"] = float(np.mean(costs))
            # ---- best-checkpoint selection (early stopping): DQN training is
            # known to be non-monotonic; we keep the network with the best
            # held-out evaluation, a standard model-selection practice. ----
            if rec["eval_cost_per_hour"] < best_eval:
                best_eval = rec["eval_cost_per_hour"]
                best_state = {k: v.clone() for k, v in agent.q.state_dict().items()}
                rec["checkpoint"] = True
            if verbose:
                star = " *best*" if rec.get("checkpoint") else ""
                print(f"[DQN] ep {ep:03d} eps={agent.epsilon:.2f} "
                      f"train={rec['train_cost_per_hour']:.1f} "
                      f"EVAL={rec['eval_cost_per_hour']:.1f}{star}")
        elif verbose and ep % 5 == 0:
            print(f"[DQN] ep {ep:03d} eps={agent.epsilon:.2f} "
                  f"train={rec['train_cost_per_hour']:.1f}")
        history.append(rec)

    if best_state is not None:                      # restore best checkpoint
        agent.q.load_state_dict(best_state)
        agent.q_target.load_state_dict(best_state)
    if model_path:
        agent.save(model_path)
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as f:
            json.dump(history, f, indent=2)
    return agent, history


def load_dqn_policy(model_path, params: dict) -> DQNPolicy:
    agent = DQNAgent(n_state_features(params))
    agent.load(model_path)
    agent.epsilon = 0.0
    return DQNPolicy(agent, training=False, greedy=True)
