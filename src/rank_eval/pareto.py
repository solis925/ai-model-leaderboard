"""Normalized relative cost scaling and 2D Pareto efficiency frontier extraction."""

from __future__ import annotations

import math
import statistics
from typing import Any

DEFAULT_TIER_RANK: dict[str, int] = {
    "max": 6,
    "xhigh": 5,
    "persistent": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
    "default": 0,
}


def filter_peak_tier_costs(
    by_board_tiered: dict[str, dict[str, tuple[str | int, float]]],
    tier_rank: dict[str, int] | None = None,
) -> dict[str, dict[str, float]]:
    """Keep only each model's peak reasoning tier across sub-boards before log equating.

    Prevents lower/unlabeled tiers (e.g., ``high``/``medium``/``default``) from diluting
    peak ``max`` task costs when a source lacks full-tier coverage on every sub-board.
    """
    rank_map = tier_rank if tier_rank is not None else DEFAULT_TIER_RANK

    def _rank(t: str | int) -> int:
        return t if isinstance(t, int) else rank_map.get(str(t).strip().lower(), 0)

    peak: dict[str, int] = {}
    for board in by_board_tiered.values():
        for model, (tier, cost) in board.items():
            if cost is None or cost <= 0 or not math.isfinite(cost):
                continue
            r = _rank(tier)
            if r > peak.get(model, -1):
                peak[model] = r

    out: dict[str, dict[str, float]] = {}
    for board_name, board in by_board_tiered.items():
        kept = {
            model: float(cost)
            for model, (tier, cost) in board.items()
            if cost is not None and cost > 0 and math.isfinite(cost) and _rank(tier) == peak[model]
        }
        if kept:
            out[board_name] = kept
    return out


def normalize_cost_index(
    costs: dict[str, float],
    candidates: list[str] | None = None,
) -> dict[str, float]:
    """Scale positive per-model costs relative to the pool median (`1.0x`)."""
    pool = set(candidates) if candidates is not None else None
    valid = {
        m: float(v)
        for m, v in costs.items()
        if (pool is None or m in pool) and v is not None and v > 0 and math.isfinite(v)
    }
    if not valid:
        return {}
    med = statistics.median(valid.values())
    if med <= 0:
        return {}
    return {m: round(v / med, 4) for m, v in valid.items()}


def log_equate_costs(
    by_source: dict[str, dict[str, float]],
    candidates: list[str] | None = None,
    *,
    n_iter: int = 60,
    huber_delta: float = 0.5,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Two-way Huber-IRLS additive equating in log-cost space across heterogeneous benchmarks.

    Eliminates per-source baseline shifts caused by partial benchmark coverage,
    smoothly downweights extreme single-source cost outliers (`|residual| > huber_delta`),
    and normalizes equated per-model relative cost indices around the pool median (1.0x).
    """
    pool = set(candidates) if candidates is not None else None
    y: dict[str, dict[str, float]] = {}
    for src, costs in by_source.items():
        valid = {
            m: math.log(float(v))
            for m, v in costs.items()
            if (pool is None or m in pool) and v is not None and v > 0 and math.isfinite(v)
        }
        if valid:
            y[src] = valid
    sources = list(y.keys())
    models = sorted({m for d in y.values() for m in d})
    if not sources or not models:
        return {}, {}

    def _huber_mean(vals: list[float], center: float) -> float:
        if not vals:
            return 0.0
        if not huber_delta or huber_delta <= 0:
            return sum(vals) / len(vals)
        cur = center
        for _ in range(5):
            num = 0.0
            den = 0.0
            for v in vals:
                r = abs(v - cur)
                w = 1.0 if r <= huber_delta else huber_delta / r
                num += w * v
                den += w
            cur = num / den if den else cur
        return cur

    alpha = {m: 0.0 for m in models}
    bias = {s: 0.0 for s in sources}
    for _ in range(n_iter):
        for s in sources:
            bias[s] = _huber_mean([y[s][m] - alpha[m] for m in y[s]], bias[s])
        new_a = {
            m: _huber_mean([y[s][m] - bias[s] for s in sources if m in y[s]], alpha[m])
            for m in models
        }
        med_a = statistics.median(new_a.values())
        max_d = 0.0
        for m in models:
            new_a[m] -= med_a
            max_d = max(max_d, abs(new_a[m] - alpha[m]))
        alpha = new_a
        if max_d < 1e-8:
            break

    for s in sources:
        bias[s] = _huber_mean([y[s][m] - alpha[m] for m in y[s]], bias[s])

    rel_cost = {m: round(math.exp(alpha[m]), 4) for m in models}
    eq_src = {s: {m: round(math.exp(y[s][m] - bias[s]), 4) for m in y[s]} for s in sources}
    return rel_cost, eq_src


def extract_pareto_frontier(
    points: list[dict[str, Any]],
    *,
    x_key: str = "x",
    y_key: str = "y",
) -> list[str]:
    """Identify non-dominated model names minimizing `x_key` (cost) and maximizing `y_key` (score)."""
    ordered = sorted(points, key=lambda p: (float(p[x_key]), -float(p[y_key])))
    best_y = -math.inf
    frontier: list[str] = []
    for p in ordered:
        y = float(p[y_key])
        if y > best_y:
            frontier.append(str(p["model"]))
            best_y = y
    return frontier
