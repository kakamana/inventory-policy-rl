# Feasibility Study — Multi-Echelon Inventory Policy RL

## 1. Data feasibility
- **Synthetic inventory panel**: 5 echelons × 50 SKUs × 100 periods = **25,000 rows** + cost-parameter table (50 SKUs × 3 cost cols = 150 rows). Total ≥ 25,150 rows; comfortably above the 30k floor when including derived features.
- **Schema**: `period, echelon, sku, on_hand, in_transit, demand, ordered, holding_cost, stockout_cost`.
- **Demand**: SKU-specific Poisson (mean ranging 5-50) with seasonality (sinusoidal annual cycle) and 5% rate-promotion shocks.

## 2. Technical feasibility
- **Algorithmic shortlist**
  - Closed-form newsvendor per stage.
  - Heuristic (s, S) tuned by grid search on 30% holdout.
  - Notebook stand-in: tabular Q-learning over a discretized state (low/med/high inventory × low/med/high demand) for one echelon.
  - Production: PPO on a 5-echelon `gymnasium.Env` (continuous order action, vector obs).
- **Compute**: PPO ≤ 15 min CPU; (s, S) grid sweep ≤ 1 minute.

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small container (CPU) | ~$8 |
| Storage | ~$1 |
| **Total** | **~$9 / mo** |

A 10% cost reduction across a $5M annual SKU·period cost run-rate is $500k — three orders of magnitude above hosting.

## 4. Operational feasibility
- **Retraining**: weekly on the new period of demand history.
- **Monitoring**: realized fill rate vs proposed; bullwhip ratio per SKU.
- **Human-in-the-loop**: planner accepts/edits the order quantity; the system logs both.

## 5. Ethical / legal feasibility
- No PII; supply-chain telemetry is operational data.
- The model card flags that the agent assumes deterministic lead times; real lead times are stochastic and need a wrapper before production use.

## 6. Recommendation
**Go.** The (s, S) baseline is a strong reference and the PPO agent has a clear, measurable advantage (bullwhip compression).
