# Data Sources — #46 Multi-Echelon Inventory Policy RL

## Primary
| # | Source | URL | Use | License |
|---|--------|-----|-----|---------|
| 1 | Synthetic inventory generator | `src/inventory_rl/data.py` | 5 echelons × 50 SKUs × 100 periods | MIT |

## Reference
| Source | URL | Use |
|--------|-----|-----|
| Lee, Padmanabhan, Whang (1997) | https://sloanreview.mit.edu/article/the-bullwhip-effect-in-supply-chains/ | Bullwhip definition + diagnostic |
| Beer Distribution Game | https://en.wikipedia.org/wiki/Beer_distribution_game | Multi-echelon canonical reference |

## How to (re)generate
```bash
python -m inventory_rl.data
```
