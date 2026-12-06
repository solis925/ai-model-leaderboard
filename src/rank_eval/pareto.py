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
