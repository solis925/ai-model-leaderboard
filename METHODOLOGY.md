# Statistical Methodology & Data Governance

This document describes the statistical normalization, missing-value imputation, rank-consistency weighting, Pareto efficiency extraction, and static robustness verification implemented in `src/rank_eval/`.

---

## 1. Anti-Contamination Data Governance (`sanitize.py`)

Heterogeneous evaluation feeds frequently contain unverified preview runs, withdrawn models, low-sample provisional entries, or disputed test slices. Before any numerical calculation:

1. **Identifier Blacklist**: Entries matching `hidden_ids` (deprecated or silently hidden evaluations) are dropped and logged.
2. **Pre-Release & Gray Marker Interception**: Candidate strings matching `preview`, `beta`, `canary`, `experimental`, `gray`, etc. are rejected so unstable A/B slices do not shift population moments.
3. **Disputed Flag Rejection**: Records marked `doubtful=True` are dropped prior to pooling.
4. **Provisional-Aware Tier Collapse**: When a model has multiple reasoning-effort or deployment tiers on the same task, selection orders by:
   `non-provisional > tier priority > highest sample count (games) > score`.

---

## 2. Normalization & Compression (`normalize.py`)

Benchmarks use incompatible scales (0–100 accuracy, Elo ratings ~900–1500, dollar-adjusted ratios). For each evaluation item $i$ across the candidate pool $M$:

$$z_{i,m} = \frac{x_{i,m} - \mu_i}{\sigma_i}, \qquad \sigma_i = \sqrt{\frac{1}{|M_i|}\sum_{m \in M_i}(x_{i,m} - \mu_i)^2}$$

Aggregated dimension scores $\bar{z}_{m,d}$ are compressed into a bounded $(1, 100)$ scale via logistic mapping anchored to the dimension distribution $(\mu_d, \sigma_d)$:

$$S_{m,d} = 1 + \frac{99}{1 + \exp\left(-\frac{\bar{z}_{m,d} - \mu_d}{\sigma_d}\right)}$$

---

## 3. Two-Phase Adaptive Hybrid Imputation (`impute.py`)

When model $m$ is missing item $i$ inside dimension $d$, naive in-place imputation allows earlier imputed values to leak into subsequent estimates. We enforce **strict two-phase isolation**:

* **Phase 1 (Read-Only Snapshot)**: Freeze the purely observed matrix $\mathcal{Z}^{\text{raw}}$. Compute:
  - Global baseline $\bar{g}_m$: mean observed z-score across all items completed by model $m$.
  - Within-dimension mean $\bar{z}_{m,d}^{(-i)}$ over $n_{m,d}$ observed peer items ($j \neq i$).
  - Adaptive sufficiency threshold $\tau(|D_d|)$: `2` when $|D_d| \le 5$, `3` when $|D_d| \le 8$, else `4`.
  - Hybrid blend weight:

$$w = \begin{cases} 1.0, & n_{m,d} \ge \tau(|D_d|) \\ 0.2, & 0 < n_{m,d} < \tau(|D_d|) \\ 0.0, & n_{m,d} = 0 \end{cases}, \qquad \hat{z}_{i,m} = w \cdot \bar{z}_{m,d}^{(-i)} + (1 - w) \cdot \bar{g}_m$$

* **Phase 2 (Batch Commit)**: All $\hat{z}_{i,m}$ entries are written simultaneously after Phase 1 completes, guaranteeing iteration-order invariance.

---

## 4. Non-Parametric $1/r$ Rank Consistency (`consistency.py`)

Standard Spearman/Kendall correlations weight top ranks and bottom ranks equally. In frontier model selection, ordering fidelity among top-tier models is far more critical than noisy permutations in lower-ranked tails. Given descending average ranks $p(m)$ on an anchor reference and $q(m)$ on target item $i$:

$$C(p, q) = \frac{\sum_{m \in \text{common}} \frac{1}{p(m)} \cdot \frac{1}{1 + |p(m) - q(m)|}}{\sum_{m \in \text{common}} \frac{1}{p(m)}}$$

Candidate items within a dimension receive base integer rank weights $w_0 \in \{1, \dots, K\}$ according to $C(p, q_i)$. To prevent sparse items with low candidate coverage from magnifying imputed proxies without introducing fractional weights, items in each dimension are dynamically ordered by $w_0 \cdot (n_{\text{present}} / N)$ and re-indexed to contiguous integers $1, \dots, K$ whenever models or items are added or removed.

---

## 5. Relative Cost & Pareto Efficiency Frontier (`pareto.py`)

Given positive pre-normalized cost measurements $c_m$ per candidate:

1. Normalize relative to the pool median so the reference model equals `1.00x`: $I_m = c_m / \text{median}(c)$.
2. Identify the non-dominated **Pareto Frontier**: models $m$ for which no other model satisfies both $I_o \le I_m$ and $S_o \ge S_m$ (with at least one strict inequality), solved in $O(N \log N)$ via monotonic sweep after sorting by $(I_m, -S_m)$.

---

## 6. Single-Snapshot Static Robustness (`robustness.py`)

Rather than publishing mutable historical snapshots, ranking reliability on a static snapshot is audited via:

1. **Weight-Sensitivity Spearman $\rho$**: Tie-corrected rank correlation between the weighted composite ranking and equal-weight ($w_d = 1$) ranking across all models.
2. **Missing-Value Perturbation Intervals ($\pm\delta\sigma$)**: Let $\alpha_{m,d}$ denote the fraction of dimension $d$'s total item weight contributed by imputed items for model $m$. Holding other models fixed (ceteris paribus), each dimension z-score is perturbed by $\pm \delta \cdot \alpha_{m,d}$ (with $\delta = 0.5$) and propagated through the nonlinear logistic transform and dimension weights to yield `[score_lo, score_hi]` and coarse confidence tiers (`H` $\ge 95\%$, `M` $\ge 80\%$, `L` $< 80\%$).
