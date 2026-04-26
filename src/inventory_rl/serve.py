"""Inference for the API.

Returns a recommended_action + expected_cost + frontier_position per SKU.
The frontier_position is in [0, 1] — 0 = on the (s, S) baseline frontier,
1 = on the agent's improved frontier.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from . import models
from .data import PROCESSED


@lru_cache(maxsize=1)
def _load_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not (PROCESSED / "inventory_panel.parquet").exists():
        from .data import make_processed
        return make_processed()
    panel = pd.read_parquet(PROCESSED / "inventory_panel.parquet")
    skus = pd.read_parquet(PROCESSED / "sku_costs.parquet")
    return panel, skus


def policy_recommendation(sku: str, demand_dist: dict[str, float] | None = None,
                          costs: dict[str, float] | None = None) -> dict[str, Any]:
    """Return the next-period recommended order quantity at echelon 5.

    Combines newsvendor and (s, S) for an interpretable answer; the RL policy
    can be plugged in later by swapping `models.train_ppo` artifacts.
    """
    panel, skus = _load_panel()
    if sku not in set(skus["sku"]):
        raise ValueError(f"unknown sku: {sku}")

    row = skus[skus["sku"] == sku].iloc[0]
    base_lambda = float((demand_dist or {}).get("lambda", row["base_lambda"]))
    holding = float((costs or {}).get("holding", row["holding_cost"]))
    stockout = float((costs or {}).get("stockout", row["stockout_cost"]))
    ordering = float((costs or {}).get("ordering", row["ordering_cost"]))

    # Newsvendor closed-form
    nv = models.newsvendor_qty(holding, stockout, base_lambda)

    # (s, S) tuning on this SKU's historical store demand
    store = panel[(panel["sku"] == sku) & (panel["echelon"] == 5)].sort_values("period")
    demand = store["demand"].values
    ss = models.tune_ss(demand, holding, stockout, ordering)

    # Expected per-period cost from the (s, S) sim
    expected_cost = ss["total_cost"] / max(ss["n_periods"], 1)

    # Frontier_position — placeholder until PPO leaderboard is wired
    # Score is 0 if cost is at baseline, 1 if 25% below baseline.
    naive_cost = (holding + stockout) * base_lambda * 0.5
    pct_better = max(0.0, min(1.0, (naive_cost - expected_cost) / (0.25 * naive_cost + 1e-9)))

    recommended_action = int(round(0.5 * nv + 0.5 * (ss["S"] - ss["s"])))
    return dict(
        recommended_action=recommended_action,
        expected_cost=round(float(expected_cost), 4),
        frontier_position=round(float(pct_better), 4),
        newsvendor_qty=int(nv),
        ss_s=int(ss["s"]),
        ss_S=int(ss["S"]),
        ss_total_cost=round(float(ss["total_cost"]), 4),
        ss_fill_rate=round(float(ss["fill_rate"]), 4),
    )
