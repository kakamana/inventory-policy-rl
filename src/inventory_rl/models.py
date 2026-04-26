"""Inventory policies:

1. `newsvendor_qty`     -- closed-form (Poisson critical-ratio).
2. `tune_ss`            -- grid-search (s, S) per SKU.
3. `train_qlearning`    -- tabular Q-learning on a small env.
4. `train_ppo`          -- Stable-Baselines3 PPO on the multi-echelon env.
"""
from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Newsvendor closed-form
# ---------------------------------------------------------------------------

def newsvendor_qty(holding: float, stockout: float, demand_lambda: float,
                   coverage_periods: int = 1) -> int:
    """Q* = F^-1(p / (p + h)) with Poisson demand over coverage_periods."""
    from scipy.stats import poisson
    crit = stockout / (stockout + holding) if (stockout + holding) > 0 else 0.5
    Q = int(poisson.ppf(crit, mu=demand_lambda * coverage_periods))
    return max(Q, 0)


# ---------------------------------------------------------------------------
# 2. (s, S) tuning by grid search
# ---------------------------------------------------------------------------

def simulate_ss(demand: np.ndarray, s: int, S: int, holding: float, stockout: float,
                ordering: float, lead_time: int = 2,
                init_on_hand: int | None = None) -> dict[str, float]:
    """One-stage simulation of an (s, S) policy. Returns total cost + fill rate."""
    on_hand = init_on_hand if init_on_hand is not None else S
    pipeline: list[tuple[int, int]] = []
    n = len(demand)
    fulfilled = 0
    requested = 0
    cost = 0.0
    for t in range(n):
        # Receive arrivals
        arrivals = sum(q for (arr, q) in pipeline if arr == t)
        on_hand += arrivals
        pipeline = [(arr, q) for (arr, q) in pipeline if arr > t]
        # Fulfill
        d = int(demand[t])
        served = min(on_hand, d)
        on_hand -= served
        fulfilled += served
        requested += d
        # Stockout cost on unmet
        cost += stockout * max(d - served, 0)
        # Holding cost on remaining
        cost += holding * on_hand
        # Order via (s, S)
        in_transit = sum(q for (_, q) in pipeline)
        ip = on_hand + in_transit
        if ip <= s:
            order = max(S - ip, 0)
            if order > 0:
                pipeline.append((t + lead_time, order))
                cost += ordering
    return dict(total_cost=float(cost),
                fill_rate=float(fulfilled / max(requested, 1)),
                n_periods=int(n))


def tune_ss(demand: np.ndarray, holding: float, stockout: float, ordering: float,
            lead_time: int = 2,
            s_grid: list[int] | None = None,
            S_grid: list[int] | None = None) -> dict[str, Any]:
    """Grid-search the best (s, S) per cost. Returns best params + score."""
    if s_grid is None:
        s_grid = list(range(0, 80, 10))
    if S_grid is None:
        S_grid = list(range(20, 200, 20))
    best = {"total_cost": float("inf")}
    for s, S in product(s_grid, S_grid):
        if S <= s:
            continue
        sim = simulate_ss(demand, s, S, holding, stockout, ordering, lead_time)
        if sim["total_cost"] < best["total_cost"]:
            best = {"s": s, "S": S, **sim}
    return best


# ---------------------------------------------------------------------------
# 3. Tabular Q-learning on a 1-echelon env
# ---------------------------------------------------------------------------

def train_qlearning(demand: np.ndarray, holding: float, stockout: float,
                    ordering: float, n_episodes: int = 600,
                    alpha: float = 0.2, gamma: float = 0.95,
                    seed: int = 42) -> dict[str, Any]:
    """3x3 state grid; action in {0, 10, 25, 50}."""
    from .features import discretize_state
    rng = np.random.default_rng(seed)
    actions = [0, 10, 25, 50]
    A = len(actions)
    Q = np.zeros((3, 3, A))
    epsilon = 0.5
    reward_curve = []
    n = len(demand)
    for ep in range(n_episodes):
        on_hand = 50
        last_demand = demand.mean()
        ep_reward = 0.0
        for t in rng.integers(1, n - 1, size=64):
            inv_b, dem_b = discretize_state(on_hand, last_demand)
            if rng.random() < epsilon:
                a = rng.integers(0, A)
            else:
                a = int(np.argmax(Q[inv_b, dem_b]))
            order = actions[a]
            on_hand += order
            d = int(demand[t])
            served = min(on_hand, d)
            on_hand -= served
            unmet = max(d - served, 0)
            cost = holding * on_hand + stockout * unmet + ordering * (1 if order > 0 else 0)
            reward = -float(cost)
            new_inv_b, new_dem_b = discretize_state(on_hand, d)
            target = reward + gamma * float(np.max(Q[new_inv_b, new_dem_b]))
            Q[inv_b, dem_b, a] += alpha * (target - Q[inv_b, dem_b, a])
            last_demand = d
            ep_reward += reward
        reward_curve.append(ep_reward)
        epsilon = max(0.05, epsilon * 0.99)
    return dict(Q=Q, actions=actions, reward_curve=reward_curve)


# ---------------------------------------------------------------------------
# 4. PPO on the multi-echelon env (production track)
# ---------------------------------------------------------------------------

def train_ppo(demand: np.ndarray, total_timesteps: int = 50_000,
              holding: float = 1.0, stockout: float = 10.0, ordering: float = 5.0):
    """Train PPO on a 5-echelon env. Requires stable-baselines3."""
    try:
        from stable_baselines3 import PPO
        import gymnasium as gym  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "stable-baselines3 + gymnasium required for the production track."
        ) from e
    from .env import MultiEchelonEnv
    env = MultiEchelonEnv(demand, holding=holding, stockout=stockout, ordering=ordering)
    model = PPO("MlpPolicy", env, verbose=0, n_steps=2048, batch_size=64)
    model.learn(total_timesteps=total_timesteps)
    return model


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

def save_ss(state: dict[str, Any], name: str = "ss_policy.pkl") -> Path:
    path = MODEL_DIR / name
    joblib.dump(state, path)
    return path


def load_ss(name: str = "ss_policy.pkl") -> dict[str, Any]:
    return joblib.load(MODEL_DIR / name)


def save_qlearning(out: dict[str, Any], name: str = "qlearn_policy.npz") -> Path:
    path = MODEL_DIR / name
    np.savez(path, Q=out["Q"], actions=np.array(out["actions"]),
             reward_curve=np.array(out["reward_curve"]))
    return path
