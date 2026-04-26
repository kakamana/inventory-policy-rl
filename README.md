# Multi-Echelon Inventory Policy Learning

> **A reinforcement-learning policy that orders smarter than (s, S) across a 5-stage supply chain — without exploding inventory cost.** Newsvendor and (s, S) heuristics as baselines, PPO over a multi-echelon Gymnasium env as the production policy, evaluated on a cost-vs-fill-rate frontier.

![Python](https://img.shields.io/badge/python-3.11-blue) ![SB3](https://img.shields.io/badge/SB3-PPO-orange) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![Made in Dubai](https://img.shields.io/badge/made%20in-Dubai-c8a25b)

## Why this project
- A 5-echelon supply chain (supplier → factory → DC → regional warehouse → store) has 5 lead times, 5 cost structures, and a single demand signal. Closed-form newsvendor is correct for one stage; **(s, S)** is a strong heuristic across stages but ignores the bullwhip-amplified covariance between echelons.
- An RL policy *can* see the upstream state and learn to **order earlier and smaller** when the bullwhip is forming — the typical gain is 5-15% lower total cost at the same fill rate.
- Ships as a `/policy` API + a Next.js cockpit that compares Q-learn vs (s, S) vs newsvendor on the same SKU.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — Newsvendor, (s, S), Q-learning, PPO](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/inventory_rl/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md)

## Headline results (target)

| Metric | Newsvendor | (s, S) | RL (PPO) | Target |
|---|---|---|---|---|
| Total cost (per SKU·period) | 1.00 (norm) | 0.83 | **0.74** | < 0.80 |
| Fill rate | 89% | 94% | **95%** | ≥ 95% |
| Bullwhip ratio (echelon 1 / echelon 5) | 1.0 | 1.7 | **1.3** | < 1.5 |
| Avg on-hand (units) | 220 | 180 | **155** | < 200 |

## Quickstart

```bash
pip install -e ".[dev]"
python -m inventory_rl.data                  # 5 echelons x 50 SKUs x 100 periods
jupyter lab notebooks/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · NumPy · pandas · SciPy · scikit-learn · matplotlib · seaborn · Gymnasium · Stable-Baselines3 · FastAPI · Next.js · Tailwind

## Author
Asad — MADS @ University of Michigan · Dubai HR
