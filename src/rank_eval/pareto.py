"""Normalized relative cost scaling and 2D Pareto efficiency frontier extraction."""

from __future__ import annotations

import math
import statistics
from typing import Any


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
    n_iter: int = 40,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Two-way additive equating in log-cost space across heterogeneous benchmarks.

    Eliminates per-source baseline shifts caused by partial benchmark coverage and
    normalizes equated per-model relative cost indices around the pool median (1.0x).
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

    alpha = {m: 0.0 for m in models}
    bias = {s: 0.0 for s in sources}
    for _ in range(n_iter):
        for s in sources:
            obs = [y[s][m] - alpha[m] for m in y[s]]
            bias[s] = sum(obs) / len(obs) if obs else 0.0
        new_a: dict[str, float] = {}
        for m in models:
            obs = [y[s][m] - bias[s] for s in sources if m in y[s]]
            new_a[m] = sum(obs) / len(obs) if obs else 0.0
        med_a = statistics.median(new_a.values())
        max_d = 0.0
        for m in models:
            new_a[m] -= med_a
            max_d = max(max_d, abs(new_a[m] - alpha[m]))
        alpha = new_a
        if max_d < 1e-8:
            break

    for s in sources:
        obs = [y[s][m] - alpha[m] for m in y[s]]
        bias[s] = sum(obs) / len(obs) if obs else 0.0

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
