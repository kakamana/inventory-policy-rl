"""Synthetic 5-echelon inventory panel generator.

Run as:
    python -m inventory_rl.data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"

N_ECHELONS = 5
N_SKUS = 50
N_PERIODS = 100
LEAD_TIMES = {1: 4, 2: 3, 3: 2, 4: 1, 5: 1}  # weeks; supplier slowest, store fastest


def _sku_table(n_skus: int = N_SKUS, seed: int = 42) -> pd.DataFrame:
    """Per-SKU cost + base demand parameters."""
    rng = np.random.default_rng(seed)
    skus = [f"SKU{i:03d}" for i in range(n_skus)]
    base_lambda = rng.uniform(5, 50, size=n_skus)
    holding = rng.lognormal(mean=0.0, sigma=0.3, size=n_skus).round(3)
    stockout = (holding * rng.uniform(5, 25, size=n_skus)).round(3)
    ordering = (holding * rng.uniform(2, 8, size=n_skus)).round(3)
    return pd.DataFrame({
        "sku": skus,
        "base_lambda": base_lambda.round(2),
        "holding_cost": holding,
        "stockout_cost": stockout,
        "ordering_cost": ordering,
    })


def _seasonal_demand(base_lambda: float, n_periods: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_periods)
    season = 1 + 0.25 * np.sin(2 * np.pi * t / 52.0)
    promo = (rng.random(n_periods) < 0.05).astype(float) * 0.5  # promotion shock
    rate = base_lambda * (season + promo)
    return rng.poisson(lam=rate)


def _ss_levels(base_lambda: float, holding: float, stockout: float) -> tuple[int, int]:
    """Tiny closed-form (s, S) seed using newsvendor critical ratio."""
    crit = stockout / (stockout + holding)
    # Approximate: order-up-to from inverse Poisson at crit ratio
    from scipy.stats import poisson
    S = int(poisson.ppf(crit, mu=base_lambda * 2))  # cover 2 weeks lead-time-ish
    s = int(0.5 * S)
    return s, max(S, s + 1)


def simulate_baseline(skus: pd.DataFrame, n_periods: int = N_PERIODS,
                      seed: int = 42) -> pd.DataFrame:
    """Forward-roll a (s, S) baseline simulation across all 5 echelons."""
    rng_seed = seed
    rows = []
    for _, row in skus.iterrows():
        sku = row["sku"]
        rng_seed += 1
        store_demand = _seasonal_demand(row["base_lambda"], n_periods, seed=rng_seed)
        s, S = _ss_levels(row["base_lambda"], row["holding_cost"], row["stockout_cost"])

        # Initialize state per echelon
        on_hand = {e: int(S) for e in range(1, N_ECHELONS + 1)}
        in_transit = {e: 0 for e in range(1, N_ECHELONS + 1)}
        # Pipeline of in-flight orders per echelon (FIFO list of (arrival_period, qty))
        pipeline = {e: [] for e in range(1, N_ECHELONS + 1)}
        # Demand at upstream echelons = orders placed by the next-downstream
        downstream_orders = {e: 0 for e in range(1, N_ECHELONS + 1)}

        for t in range(n_periods):
            # 1. Receive arrivals
            for e in range(1, N_ECHELONS + 1):
                pipeline[e] = [(arr, q) for (arr, q) in pipeline[e] if arr != t] + \
                              [(arr, q) for (arr, q) in pipeline[e] if arr > t]
                arrived = sum(q for (arr, q) in pipeline[e] if arr <= t)
                on_hand[e] += arrived
                in_transit[e] = sum(q for (arr, q) in pipeline[e] if arr > t)
                pipeline[e] = [(arr, q) for (arr, q) in pipeline[e] if arr > t]
            # 2. Demand at echelon 5 = store demand; upstream demand = downstream order from prev period
            demand_e = {5: int(store_demand[t])}
            for e in range(4, 0, -1):
                demand_e[e] = downstream_orders[e + 1]
            # 3. Fulfill demand
            for e in range(1, N_ECHELONS + 1):
                fulfilled = min(on_hand[e], demand_e[e])
                on_hand[e] -= fulfilled
            # 4. Place orders via (s, S)
            new_orders = {}
            for e in range(1, N_ECHELONS + 1):
                ip = on_hand[e] + in_transit[e]
                order = max(S - ip, 0) if ip <= s else 0
                new_orders[e] = int(order)
                if order > 0:
                    pipeline[e].append((t + LEAD_TIMES[e], order))
            downstream_orders = new_orders
            # 5. Log row per echelon
            for e in range(1, N_ECHELONS + 1):
                rows.append({
                    "period": t,
                    "echelon": e,
                    "sku": sku,
                    "on_hand": int(on_hand[e]),
                    "in_transit": int(in_transit[e]),
                    "demand": int(demand_e[e]),
                    "ordered": int(new_orders[e]),
                    "holding_cost": float(row["holding_cost"]),
                    "stockout_cost": float(row["stockout_cost"]),
                })
    return pd.DataFrame(rows)


def make_processed(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    skus = _sku_table(seed=seed)
    panel = simulate_baseline(skus, seed=seed)
    panel.to_parquet(PROCESSED / "inventory_panel.parquet", index=False)
    panel.to_csv(PROCESSED / "inventory_panel.csv", index=False)
    skus.to_parquet(PROCESSED / "sku_costs.parquet", index=False)
    skus.to_csv(PROCESSED / "sku_costs.csv", index=False)
    return panel, skus


if __name__ == "__main__":
    panel, skus = make_processed()
    print(f"wrote {len(panel):,} rows -> data/processed/inventory_panel.parquet")
    print(f"wrote {len(skus):,} rows -> data/processed/sku_costs.parquet")
    print(panel.head())
