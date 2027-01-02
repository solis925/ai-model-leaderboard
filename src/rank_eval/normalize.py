"""Cross-pool Z-score normalization and logistic score compression."""

from __future__ import annotations

import math


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def zstats(values: list[float]) -> tuple[float, float]:
    """Compute population mean and standard deviation safely (returns sd=1.0 when constant)."""
    finite = [float(v) for v in values if _is_finite_num(v)]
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
    cands = list(dict.fromkeys(candidates))
    normed: dict[str, dict[str, float]] = {}
    for item, scores in raw_matrix.items():
        pool_vals = [
            float(scores[m]) for m in cands if m in scores and _is_finite_num(scores[m])
        ]
        if len(pool_vals) < 2:
            continue
        mu, sd = zstats(pool_vals)
        normed[item] = {
            m: (float(scores[m]) - mu) / sd
            for m in cands
            if m in scores and _is_finite_num(scores[m])
        }
    return normed


def logistic_compress(value: float, mu: float = 0.0, sd: float = 1.0) -> float:
    """Compress z-scores smoothly into (1, 100) with numerical overflow protection."""
    if not math.isfinite(value) or not math.isfinite(mu):
        return math.nan
    safe_sd = sd if (math.isfinite(sd) and sd > 1e-12) else 1.0
    t = max(-40.0, min(40.0, (value - mu) / safe_sd))
    return 1.0 + 99.0 / (1.0 + math.exp(-t))


def saturate_z(value: float, limit: float = 2.5) -> float:
    """Smoothly bound extreme item-level z-scores while preserving strict monotonicity."""
    if limit <= 0:
        return float(value)
    return limit * math.tanh(float(value) / limit)


def calibrate_dynamic_scale(
    abs_z_values: list[float],
    *,
    mid: float = 52.5,
    cap: float = 42.5,
    linear_frac: float = 0.72,
) -> dict[str, float]:
    """Calibrate symmetric [mid - cap, mid + cap] linear threshold from q90(|z|)."""
    az = sorted(abs(float(v)) for v in abs_z_values if v is not None and math.isfinite(v))
    q90 = az[int(0.90 * len(az))] if az else 1.5
    l_dyn = round(max(1.2, min(1.8, q90)), 3)
    s_dyn = round((linear_frac * cap) / l_dyn, 2)
    return {"mid": mid, "cap": cap, "s": s_dyn, "l_lim": l_dyn}


def map_smooth_t(
    z: float,
    *,
    mid: float = 52.5,
    cap: float = 42.5,
    s: float = 18.68,
    l_lim: float = 1.638,
) -> float:
    """Map z-score symmetrically into [mid - cap, mid + cap] with C1 tanh tails."""
    az = abs(float(z))
    if az <= l_lim:
        return mid + s * float(z)
    lin = s * l_lim
    rem = max(1e-6, cap - lin)
    u = lin + rem * math.tanh(s * (az - l_lim) / rem)
    return mid + (u if z >= 0 else -u)


def inv_smooth_t(
    score: float,
    *,
    mid: float = 52.5,
    cap: float = 42.5,
    s: float = 18.68,
    l_lim: float = 1.638,
) -> float:
    """Exact inverse of `map_smooth_t` with tail clamping."""
    if s <= 0:
        raise ValueError("s must be positive")
    u = float(score) - mid
    au = abs(u)
    lin = s * l_lim
    if au <= lin:
        return u / s
    rem = max(1e-6, cap - lin)
    t = min(0.999999, max(0.0, (au - lin) / rem))
    az = l_lim + (rem / s) * math.atanh(t)
    return az if u >= 0 else -az
