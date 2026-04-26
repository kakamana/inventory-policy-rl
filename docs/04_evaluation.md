# Evaluation Plan — Multi-Echelon Inventory Policy RL

## 1. Held-out test
Periods 80-99 across all 50 SKUs.

## 2. Primary scorecard
| Policy | Total cost (norm) | Fill rate | Bullwhip (E1/E5) | Avg on-hand |
|--------|------------------|-----------|-------------------|-------------|
| Newsvendor (per stage) | – | – | – | – |
| (s, S) tuned | – | – | – | – |
| Tabular Q-learning (toy) | – | – | n/a | – |
| PPO (multi-echelon) | – | – | – | – |

## 3. Frontier
Cost vs fill rate, sweeping the safety-stock multiplier on (s, S) and the fill-rate weight in PPO. Each policy is a curve; the agent should sit below + to the right of the (s, S) curve.

## 4. Sensitivity
- Demand-shock magnitude {0%, 5%, 15%}.
- Holding/stockout cost ratio {1:5, 1:10, 1:25}.
- Lead time {1, 2, 4} weeks.

## 5. Subgroup
- Per-SKU class (A / B / C by demand volume).
- Per-echelon (the bullwhip story shows up here).

## 6. Robustness
- Noise injection on demand observation (10% std).
- Drop the upstream-state features → measure cost increase.

## 7. Business impact simulation
At a $5M annual cost base, a 10% reduction is ~$500k. Frontier_position scoring (0 = on baseline frontier, 1 = on agent frontier) is reported per SKU in the API response.

## 8. Deployment readiness checklist
- [ ] Cost ≤ 0.80 vs newsvendor baseline
- [ ] Fill rate ≥ 95%
- [ ] Bullwhip ratio < 1.5
- [ ] All `/policy` responses include frontier_position
- [ ] Model card filled (`mlops/model_card.md`)
