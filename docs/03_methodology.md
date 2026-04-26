# Methodology — Multi-Echelon Inventory Policy RL

Three policies, one frontier:
1. **Newsvendor** — closed-form per stage.
2. **(s, S)** — heuristic tuned by grid search.
3. **PPO** — production track on a custom Gymnasium env.

The notebooks include a **tabular Q-learning** track on a small 1-echelon environment so the methodology runs inside Dataiku.

---

## 1. Newsvendor closed-form

For a single stage with demand $D \sim F$, holding cost $h$ per unit per period, and stockout cost $p$ per unit:

$$ Q^* = F^{-1}\!\left( \frac{p}{p + h} \right). $$

The critical ratio $p/(p+h)$ tells the planner what service-level percentile of demand to cover. We compute $Q^*$ assuming Poisson demand → use the percent point function from `scipy.stats.poisson`.

## 2. (s, S) policy

Order to bring inventory position up to $S$ when on-hand drops below $s$:

$$ \text{order}_t = \begin{cases} S - \text{IP}_t & \text{if } \text{IP}_t \le s \\ 0 & \text{otherwise}\end{cases} $$

with $\text{IP}_t = \text{on\_hand}_t + \text{in\_transit}_t$. We grid-search $(s, S)$ per SKU × echelon over a coarse grid, then re-tune at fine resolution around the best cell.

## 3. Tabular Q-learning (notebook track)

Discretize state $s = (\text{inv\_bucket}, \text{demand\_bucket})$ with 3 × 3 = 9 cells; action $a \in \{0, 10, 25, 50\}$ units. Reward at step $t$:

$$ r_t = -\, \big(\, h \cdot \text{on\_hand}_t + p \cdot \max(0, D_t - \text{on\_hand}_t) + \kappa \cdot \mathbf{1}[\,a_t > 0\,]\,\big) $$

with $\kappa$ a fixed ordering cost. Bellman update:

$$ Q(s,a) \leftarrow Q(s,a) + \alpha\, [\, r + \gamma\, \max_{a'} Q(s', a') - Q(s,a)\,]. $$

Pure NumPy — Dataiku-friendly, runs in seconds.

## 4. PPO (production track)

Custom `MultiEchelonEnv(gymnasium.Env)`:
- **Observation per step**: $[\text{on\_hand}_e, \text{in\_transit}_e, \text{recent\_demand}_e]_{e=1..5}$ + SKU embedding + last action vector. Total ~ 30 dims.
- **Action**: continuous vector of 5 order quantities (one per echelon), clipped to $[0, Q_{\max}]$.
- **Reward**: negative total system cost per step + fill-rate floor penalty.

PPO clipped objective (same form as #45):

$$ L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_t\big[\, \min(\rho_t \hat A_t, \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat A_t)\,\big]. $$

> **Dataiku note**: notebooks use the newsvendor + (s, S) + tabular Q-learning track. The PPO production track lives in `src/inventory_rl/models.py::train_ppo`.

## 5. Cross-validation
- Train on periods 0-79, test on 80-99.
- Per-SKU evaluation; aggregate to a per-policy frontier.

## 6. Evaluation metrics
| Policy | Primary | Secondary |
|--------|---------|-----------|
| Newsvendor | Total cost | Fill rate |
| (s, S) | Total cost | Fill rate, bullwhip |
| Q-learning toy | Total cost vs grid-best | Convergence curve |
| PPO | Total cost | Fill rate, bullwhip |

## 7. Bullwhip diagnostic

For order-quantity series $O_e$ at echelon $e$:

$$ \text{Bullwhip}_{e \to 1} = \frac{\mathrm{Var}(O_e)}{\mathrm{Var}(O_1)}. $$

The textbook bullwhip rises at each upstream stage; our gate is $\text{Bullwhip}_{5 \to 1} < 1.5$.

## 8. References
- Arrow, Harris, Marschak, *Optimal Inventory Policy*, Econometrica, 1951.
- Lee, Padmanabhan, Whang, *The Bullwhip Effect in Supply Chains*, Sloan Mgmt Rev, 1997.
- Schulman et al., *PPO Algorithms*, 2017.
- Oroojlooyjadid et al., *A Deep Q-Network for the Beer Game*, 2017.
