"""Feature engineering for inventory policies."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["on_hand", "in_transit", "demand", "ordered",
           "holding_cost", "stockout_cost",
           "demand_roll4", "demand_roll12"]
CATEGORICAL = ["echelon"]


def add_engineered(panel: pd.DataFrame) -> pd.DataFrame:
    """Add lag/roll features used by both heuristics and the RL state encoder."""
    out = panel.sort_values(["sku", "echelon", "period"]).copy()
    grp = out.groupby(["sku", "echelon"])
    out["demand_roll4"] = grp["demand"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).mean()).fillna(0)
    out["demand_roll12"] = grp["demand"].transform(
        lambda s: s.shift(1).rolling(12, min_periods=1).mean()).fillna(0)
    out["inv_position"] = out["on_hand"] + out["in_transit"]
    return out


def discretize_state(on_hand: int, demand_recent: float,
                     inv_buckets=(20, 80), demand_buckets=(10, 30)) -> tuple[int, int]:
    """3x3 state grid used by tabular Q-learning."""
    inv_b = 0 if on_hand < inv_buckets[0] else (1 if on_hand < inv_buckets[1] else 2)
    dem_b = 0 if demand_recent < demand_buckets[0] else (1 if demand_recent < demand_buckets[1] else 2)
    return inv_b, dem_b


def build_feature_pipeline() -> Pipeline:
    numeric = Pipeline(steps=[("scaler", StandardScaler())])
    categorical = Pipeline(
        steps=[("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC),
            ("cat", categorical, CATEGORICAL),
        ]
    )
    return Pipeline(steps=[("pre", pre)])
