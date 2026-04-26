"""Custom 5-echelon Gymnasium env for the production PPO track."""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except ImportError:
    _HAS_GYM = False

N_ECHELONS = 5
LEAD_TIMES = [4, 3, 2, 1, 1]


if _HAS_GYM:

    class MultiEchelonEnv(gym.Env):
        """Demand at echelon 5 is the time series; upstream demand = previous-period orders."""

        metadata = {"render_modes": []}

        def __init__(self, demand: np.ndarray, holding: float = 1.0,
                     stockout: float = 10.0, ordering: float = 5.0,
                     max_order: int = 200, fill_floor_penalty: float = 100.0,
                     seed: int = 42):
            super().__init__()
            self.demand = np.asarray(demand)
            self.T = len(self.demand)
            self.holding = holding
            self.stockout = stockout
            self.ordering = ordering
            self.max_order = max_order
            self.fill_floor_penalty = fill_floor_penalty
            self.rng = np.random.default_rng(seed)

            self.observation_space = spaces.Box(low=-1e3, high=1e4,
                                                shape=(N_ECHELONS * 3 + 1,), dtype=np.float32)
            self.action_space = spaces.Box(low=0.0, high=1.0,
                                           shape=(N_ECHELONS,), dtype=np.float32)
            self.reset()

        def _obs(self) -> np.ndarray:
            recent_demand = float(self.demand[max(0, self.t - 1)])
            obs = np.concatenate([
                self.on_hand.astype(np.float32),
                self.in_transit.astype(np.float32),
                np.array(self.last_orders, dtype=np.float32),
                np.array([recent_demand], dtype=np.float32),
            ])
            return obs

        def reset(self, seed: int | None = None, options=None):
            super().reset(seed=seed)
            self.t = 0
            self.on_hand = np.full(N_ECHELONS, 80, dtype=np.int64)
            self.in_transit = np.zeros(N_ECHELONS, dtype=np.int64)
            self.pipelines = [[] for _ in range(N_ECHELONS)]
            self.last_orders = np.zeros(N_ECHELONS, dtype=np.int64)
            return self._obs(), {}

        def step(self, action: np.ndarray):
            # Receive arrivals
            for e in range(N_ECHELONS):
                arrivals = sum(q for (arr, q) in self.pipelines[e] if arr == self.t)
                self.on_hand[e] += arrivals
                self.pipelines[e] = [(arr, q) for (arr, q) in self.pipelines[e] if arr > self.t]
                self.in_transit[e] = sum(q for (_, q) in self.pipelines[e])

            # Demand: echelon 5 = exogenous; upstream = previous downstream order
            demand = np.zeros(N_ECHELONS, dtype=np.int64)
            demand[-1] = int(self.demand[self.t])
            for e in range(N_ECHELONS - 2, -1, -1):
                demand[e] = int(self.last_orders[e + 1])

            # Fulfill
            served = np.minimum(self.on_hand, demand)
            unmet = demand - served
            self.on_hand -= served

            # Cost
            holding_cost = self.holding * self.on_hand.sum()
            stockout_cost = self.stockout * unmet.sum()
            order_qty = np.clip(action * self.max_order, 0, self.max_order).astype(np.int64)
            ordering_cost = self.ordering * (order_qty > 0).sum()
            reward = -float(holding_cost + stockout_cost + ordering_cost)

            # Fill-floor penalty
            fill = served.sum() / max(demand.sum(), 1)
            if fill < 0.9:
                reward -= self.fill_floor_penalty * (0.9 - fill)

            # Place orders
            for e in range(N_ECHELONS):
                if order_qty[e] > 0:
                    self.pipelines[e].append((self.t + LEAD_TIMES[e], int(order_qty[e])))
            self.last_orders = order_qty
            self.t += 1
            terminated = self.t >= self.T - 1
            return self._obs(), float(reward), bool(terminated), False, {}
