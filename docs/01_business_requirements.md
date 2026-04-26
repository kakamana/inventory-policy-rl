# Business Requirements — Multi-Echelon Inventory Policy RL

## 1. Problem Statement
A 5-echelon supply chain (supplier → factory → DC → regional warehouse → store) carries 50 SKUs across 100 weekly periods. The current ordering policy is a per-stage **(s, S)** rule tuned with classical newsvendor calibration. It works — but the bullwhip effect amplifies orders at each upstream stage, and total system cost runs ~15-20% above the theoretical minimum.

The goal is a **policy that proposes weekly order quantities at each echelon** so that fill rate stays ≥ 95% while total system cost drops by ≥ 10%.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Supply-chain planner | Lower cost, fewer stockouts | Cost down ≥ 10% at same fill rate |
| Demand-planning lead | Stable signal upstream | Bullwhip ratio (E1/E5) < 1.5 |
| Warehouse ops | Less safety stock to handle | On-hand units ≤ 200 average |
| Finance | Working-capital release | Inventory $ down ≥ 10% YoY |
| Risk / compliance | Auditable, deterministic policy | Same input → same output |

## 3. Business Objectives
1. Match or exceed fill rate of (s, S) — **≥ 95%**.
2. Cut total per-SKU per-period cost by **≥ 10%** vs (s, S).
3. Compress bullwhip ratio (echelon 1 / echelon 5) **< 1.5**.
4. Ship a per-SKU API that returns the recommended order quantity **and** its position on the cost-vs-fill frontier.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Total cost (norm) | (holding + stockout + ordering) per SKU·period | ≤ 0.80 | 1.00 |
| Fill rate | demand met / demand requested | ≥ 95% | 94% |
| Bullwhip ratio | Var(orders E1) / Var(orders E5) | < 1.5 | 1.7 |
| Avg on-hand | mean(on_hand) | ≤ 200 units | 220 |
| API p95 latency | end-to-end | < 200 ms | n/a |

## 5. Scope
**In scope:** weekly orders, 5 echelons, 50 SKUs, single warehouse per echelon, no transshipment.
**Out of scope:** multi-warehouse-per-echelon, returns, perishable inventory, capacity constraints (modeled later).

## 6. Constraints & Assumptions
- Lead times deterministic per echelon (1 to 4 weeks upstream).
- Demand at the store is the only stochastic input; upstream demand = aggregated downstream orders.
- Holding, stockout, and ordering costs known per SKU.
- No information sharing across echelons in the baseline; the RL agent IS allowed to see upstream state — this is the demonstrated value-add.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Policy degenerates into low-cost / low-fill | Medium | High | Hard fill-rate floor in reward |
| Generalization breaks on unseen SKU | Medium | Medium | SKU embedding in observation |
| Look-ahead in demand features | Low | High | All features `.shift(1)` + tested |

## 8. Timeline
- **Week 1** — synthetic 5-echelon panel + EDA + (s, S) baseline
- **Week 2** — newsvendor closed-form + cost-vs-fill frontier
- **Week 3** — Q-learning toy + PPO on multi-echelon env
- **Week 4** — API, UI, model card
