# Data Card — #46 Multi-Echelon Inventory Policy RL

## Dataset composition
| Layer | Source | Rows × cols | Purpose |
|-------|--------|-------------|---------|
| Inventory panel (synthetic) | `src/inventory_rl/data.py` | 5 × 50 × 100 = 25,000 rows | Per-period, per-echelon state + demand + order |
| Cost params (synthetic) | `src/inventory_rl/data.py` | 50 SKUs × 3 cols | Holding, stockout, ordering cost per SKU |

## Schema (long format)
| Column | Type | Description |
|--------|------|-------------|
| `period` | int | Week index 0-99 |
| `echelon` | int | 1 (supplier) → 5 (store) |
| `sku` | str | One of `SKU000`..`SKU049` |
| `on_hand` | int | End-of-period units in stock |
| `in_transit` | int | Units in pipeline |
| `demand` | int | Realized demand (Poisson with seasonality) |
| `ordered` | int | Units ordered this period |
| `holding_cost` | float | Per-unit per-period |
| `stockout_cost` | float | Per-unit lost sale |

## Generation
- **Demand**: SKU-specific Poisson(λ_sku) with annual sinusoidal seasonality and 5% rate-promotion shocks.
- **Initial state**: simulator runs the (s, S) baseline forward to populate `on_hand`, `in_transit`, `ordered`.
- **Costs**: drawn once from a log-normal distribution; bounded for realism.

## Known biases
- Lead times are deterministic; real-world variability would push true bullwhip higher.
- No transshipment between warehouses.
- 100-period horizon ≈ 2 years; longer horizons may surface additional cycles.

## PII
None. Synthetic only.

## Splits
- Train: periods 0-79.
- Test: periods 80-99.

## Reproducing
```bash
python -m inventory_rl.data
```

## Licensing
Code MIT; data synthetic and unencumbered.
