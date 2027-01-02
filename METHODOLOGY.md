# Statistical Methodology (V2)

This document specifies the V2 mathematical pipeline implemented in `src/rank_eval/`, prioritizing first-principles fairness, zero cross-dimension imputation leakage, dual-frontier Cost/Speed Pareto analysis, and transparent interpretability on a symmetric `[10, 95]` scale.

![Rank-Consistency Eval Architecture](docs/pipeline_overview.svg)

---

## 1. Anti-Contamination Filtering & Peak-Tier Alignment (`sanitize.py`)

Heterogeneous evaluation feeds frequently contain unverified preview runs, withdrawn models, low-sample provisional entries, or inconsistent reasoning-effort tiers. Before any numerical calculation:

1. **Identifier Blacklist**: Entries matching `hidden_ids` (deprecated or silently hidden evaluations) are dropped and logged.
2. **Pre-Release & Gray Marker Interception**: Candidate strings matching `preview`, `beta`, `canary`, `experimental`, `gray`, etc. are rejected so unstable A/B slices do not shift population moments.
3. **Disputed Flag Rejection**: Records marked `doubtful=True` are dropped prior to pooling.
4. **Unified Peak-Tier Collapse**: To ensure all benchmarks measure peak official non-preview capability rather than mismatched reasoning budgets, multiple variants per `(item, model)` are collapsed by:
   `non-provisional > tier priority (max > xhigh > persistent > high > medium > low) > highest sample count (games) > score`.

---

## 2. Subset Z-Score & Smooth Item Saturation (`normalize.py`)

For each evaluation item $i$ across the observed candidate subset $M_i \subseteq M$ ($|M_i| \ge 2$):

$$z_{i,m} = \frac{x_{i,m} - \mu_i}{\sigma_i}, \qquad \sigma_i = \sqrt{\frac{1}{|M_i|}\sum_{m \in M_i}(x_{i,m} - \mu_i)^2}$$

To prevent single-item outliers (e.g., `+4σ` ceiling noise on sparse benchmarks) from dominating an entire dimension while preserving strict monotonicity of rankings, each item z-score undergoes smooth saturation:

$$\tilde{z}_{i,m} = 2.5 \cdot \tanh\left(\frac{z_{i,m}}{2.5}\right)$$

Inside $|\tilde{z}| \le 1.5\sigma$, gaps remain nearly linear; extreme tails asymptotically approach $\pm 2.5\sigma$.

---

## 3. Within-Dimension Two-Way Equating (`equate.py`)

Unlike legacy cross-dimension imputation (`impute.py`, retained only for backward-compatibility tests), V2 performs **zero cross-dimension score guessing**. Missing items are never fabricated from other dimensions. Instead, inside each dimension $d$:

1. **Two-Way Additive Equating (30 iterations)**: Because hard/elite items are often tested primarily on stronger models, raw item averages can unfairly penalize top contenders. We iteratively solve item difficulty offsets $b_i$ and model abilities $\alpha_m$ using only models observed inside dimension $d$:
   $$b_i = \frac{1}{|M_i|}\sum_{m \in M_i} \alpha_m, \qquad \bar{z}_{d,m} = \frac{\sum_{i \in O_{d,m}} w_i (\tilde{z}_{i,m} + b_i)}{\sum_{i \in O_{d,m}} w_i}$$
   where $O_{d,m}$ is the set of items in dimension $d$ actually observed for model $m$.
---

## 4. Empirical Bayes Shrinkage & Symmetric Dynamic `[10, 95]` Scale (`equate.py`, `normalize.py`)

Standardizing $\bar{z}_{d,m}$ within dimension $d$ to $z_{0,d,m}$ can amplify small-sample noise when a model completes only a small fraction of weights in $d$. Let $p_{d,m} = (\sum_{i \in O_{d,m}} w_i) / (\sum_{i \in D_d} w_i)$ be the effective weight coverage. Each dimension computes its own noise-to-signal ratio $\kappa_d$ dynamically:

$$\kappa_d = \operatorname{clip}\left(\frac{\hat{\sigma}_{e,d}^2}{|D_d| \cdot \hat{\sigma}_{\mu,d}^2},\; 0.05,\; 0.35\right), \qquad \lambda_{d,m} = \frac{p_{d,m}}{p_{d,m} + \kappa_d (1 - p_{d,m})}$$

Models with 100% dimension coverage ($p_{d,m} = 1$) receive $\lambda_{d,m} = 1$ (zero shrinkage), while sparse models shrink proportionally toward the dimension mean before final dimension standardization $z_{d,m}$.

To eliminate edge crowding near `20–80` or extreme `<10` / `~100` tails, we calibrate a **symmetric dynamic smooth T-score** centered at `mid = 52.5` with half-width `cap = 42.5` (bounds `[10, 95]`):

- Set threshold $L = \operatorname{clip}\left(q_{0.90}(\{|z_{d,m}|\}),\; 1.2,\; 1.8\right)$ and linear slope $s = \frac{0.72 \cdot \text{cap}}{L}$.
- Map every dimension score strictly monotonically via:

$$S_{d,m} = \begin{cases} \text{mid} + s \cdot z_{d,m}, & |z_{d,m}| \le L \\ \text{mid} + \operatorname{sgn}(z_{d,m}) \left[sL + (\text{cap} - sL)\tanh\left(\frac{s(|z_{d,m}| - L)}{\text{cap} - sL}\right)\right], & |z_{d,m}| > L \end{cases}$$

Overall composite scores are the direct weighted arithmetic mean of $S_{d,m}$ across dimensions.

---

## 5. Rank-Consistency Weighting, Multi-Source Log Cost, and Robustness (`consistency.py`, `pareto.py`, `robustness.py`)

1. **Anchor-Aligned Integer Weighting**: Items inside dimension $d$ are ranked against the dimension anchor via non-parametric top-weighted rank consistency with competition tie-breaking (`minranks_desc`), assigning contiguous integers $N, \dots, 1$.
2. **Multi-Source Log-Domain Cost Index (Strict Same-Tier + Huber-IRLS)**: Before equating costs across sub-boards, every model is strictly locked to its **peak reasoning tier** within each source (`max > xhigh > persistent > high > medium > low > default`; lower/unlabeled tiers are excluded when a higher tier exists, preventing `3–10×` effort-budget dilution). Across heterogeneous cost benchmarks $c_{s,m} > 0$, iterative two-way additive equating in $\log c_{s,m}$ with Huber-IRLS (`δ = 0.5`, full weight inside `~0.61x–1.65x`, linear downweighting on extreme single-source outliers) eliminates per-source baseline shifts from partial coverage while staying robust against cost spikes, scaled so pool median $= 1.00\text{x}$. The Pareto frontier extracts non-dominated models in $O(N \log N)$.
3. **Dual-Mode Speed vs Intelligence Frontier (`pareto.py`)**: Two complementary non-dominated frontiers are extracted in $O(N \log N)$ via `extract_speed_frontier(..., lower_is_better=...)`:
   - **Relative Task Duration (`lower_is_better=True`, default)**: Multi-source end-to-end latency/elapsed-time benchmarks are equated via Huber-IRLS (`δ = 0.5`) in log space (`log_equate_latency`) to a `1.00x` pool median (capturing both reasoning token budget and decoding speed). Lower is faster.
   - **Output Throughput (`lower_is_better=False`)**: Peak-aligned output speed (`tok/s`), where higher is faster. Non-finite or non-positive measurements are excluded automatically.
4. **Dual-Frontier Sweetspots (`find_dual_frontier_sweetspots`)**: To distinguish extreme low-cost/low-score endpoints from high-value all-rounders, the engine intersects Cost and Speed frontiers and checks pool medians:
   - **Dual Frontier**: $F_{\text{dual}} = F_{\text{cost}} \cap F_{\text{speed}}$ (non-dominated on both axes).
   - **Median Sweetspots**: Models with complete valid `(score, cost, latency)` satisfying $S_m \ge \operatorname{med}(S)$, $C_m \le \operatorname{med}(C)$, and $L_m \le \operatorname{med}(L)$ (or $\ge$ when using throughput).
   - **Gold Sweetspots**: $F_{\text{dual}} \cap \text{MedianSweetspots}$, identifying frontier models that outperform the pool median across all three axes simultaneously.
5. **Finite-Population Uncertainty & Preset Weight Sensitivity (`robustness.py`)**: Missing-item variance inside dimension $d$ induces a finite-population standard error $\text{SE}_{d,m} \propto \sqrt{(1 - p_{d,m}) \sum w_i^2 / (\sum w_i)^2}$, propagated through exact inverse mapping `inv_smooth_t` and `map_smooth_t` to yield `[score_lo, score_hi]` alongside tie-aware Spearman $\rho$ vs equal weights. Additionally, `evaluate_preset_sensitivity` evaluates custom scenario weight presets against the baseline via a symmetric pairwise Spearman $\rho$ matrix and Top-$K$ overlap diagnostics.
