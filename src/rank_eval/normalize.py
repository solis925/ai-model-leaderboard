"""Cross-pool Z-score normalization and logistic score compression."""

from __future__ import annotations

import math


def zstats(values: list[float]) -> tuple[float, float]:
    """Compute population mean and standard deviation safely (returns sd=1.0 when constant)."""
    finite = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return 0.0, 1.0
    if len(finite) == 1:
        return finite[0], 1.0
    mu = sum(finite) / len(finite)
    var = sum((x - mu) ** 2 for x in finite) / len(finite)
    sd = math.sqrt(var) if var > 1e-12 else 1.0
    return mu, sd


def normalize_items(
    raw_matrix: dict[str, dict[str, float]],
    candidates: list[str],
) -> dict[str, dict[str, float]]:
    """Z-score normalize every evaluation item within the candidate model pool."""
    cset = set(candidates)
    normed: dict[str, dict[str, float]] = {}
    for item, scores in raw_matrix.items():
        pool_vals = [float(scores[m]) for m in candidates if m in scores and math.isfinite(scores[m])]
        if len(pool_vals) < 2:
            continue
        mu, sd = zstats(pool_vals)
        normed[item] = {
            m: (float(scores[m]) - mu) / sd
            for m in cset
            if m in scores and math.isfinite(scores[m])
        }
    return normed


def logistic_compress(value: float, mu: float = 0.0, sd: float = 1.0) -> float:
    """Compress z-scores smoothly into (1, 100) with numerical overflow protection."""
    safe_sd = sd if sd > 1e-12 else 1.0
    t = max(-40.0, min(40.0, (value - mu) / safe_sd))
    return 1.0 + 99.0 / (1.0 + math.exp(-t))
