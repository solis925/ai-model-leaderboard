"""Static robustness checks: tie-aware Spearman rho, Top-K overlap, and perturbation bands."""

from __future__ import annotations

import math
from typing import Any

from .normalize import inv_smooth_t, logistic_compress, map_smooth_t


def _avg_ranks(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(values.items(), key=lambda kv: (-kv[1], kv[0]))
    ranks: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][1] == ordered[i][1]:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[ordered[k][0]] = avg_r
        i = j
    return ranks


def spearman_rho(scores_a: dict[str, float], scores_b: dict[str, float]) -> float | None:
    """Compute tie-aware Spearman rank correlation coefficient in [-1, 1]."""
    common = [k for k in scores_a if k in scores_b]
    n = len(common)
    if n < 3:
        return None
    ra = _avg_ranks({k: float(scores_a[k]) for k in common})
    rb = _avg_ranks({k: float(scores_b[k]) for k in common})
    ma = sum(ra.values()) / n
    mb = sum(rb.values()) / n
    num = sum((ra[k] - ma) * (rb[k] - mb) for k in common)
    da = sum((ra[k] - ma) ** 2 for k in common)
    db = sum((rb[k] - mb) ** 2 for k in common)
    den = math.sqrt(da * db)
    if den <= 1e-12:
        return 1.0
    return max(-1.0, min(1.0, num / den))


def topk_overlap(scores_a: dict[str, float], scores_b: dict[str, float], k: int = 10) -> int:
    """Count shared models among the top-k highest-scoring entries."""
    common = set(scores_a) & set(scores_b)
    if not common or k <= 0:
        return 0
    k_eff = min(k, len(common))
    top_a = {m for m, _ in sorted(((m, scores_a[m]) for m in common), key=lambda x: (-x[1], x[0]))[:k_eff]}
    top_b = {m for m, _ in sorted(((m, scores_b[m]) for m in common), key=lambda x: (-x[1], x[0]))[:k_eff]}
    return len(top_a & top_b)


def confidence_tier(coverage_pct: float) -> str:
    """Map observed item coverage (%) into coarse H / M / L tiers."""
    if coverage_pct >= 95.0:
        return "H"
    if coverage_pct >= 80.0:
        return "M"
    return "L"


def inv_logistic_compress(score: float, mu: float = 0.0, sd: float = 1.0) -> float:
    """Invert logistic_compress(v, mu, sd) safely with edge clamping."""
    safe_sd = sd if sd > 1e-12 else 1.0
    t = max(1e-6, min(98.999999, float(score) - 1.0))
    return mu + safe_sd * math.log(t / (99.0 - t))


def perturbation_bands(
    dim_scores: dict[str, dict[str, float]],
    dim_meta: dict[str, dict[str, float]],
    dim_weights: dict[str, float],
    imputed_weight_frac: dict[str, dict[str, float]],
    *,
    delta_sigma: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Compute +/- delta_sigma score & rank sensitivity bands per model (ceteris paribus)."""
    if delta_sigma < 0:
        raise ValueError("delta_sigma must be non-negative")

    dims = list(dim_weights.keys())
    baseline: dict[str, float] = {}
    for m, dmap in dim_scores.items():
        num = sum(dim_weights[d] * dmap[d] for d in dims if d in dmap and (dim_weights[d] or 0) > 0)
        den = sum(dim_weights[d] for d in dims if d in dmap and (dim_weights[d] or 0) > 0)
        if den > 0:
            baseline[m] = num / den

    out: dict[str, dict[str, Any]] = {}
    for m, base_score in baseline.items():
        lo_num = hi_num = den = 0.0
        for d in dims:
            w = dim_weights.get(d, 0.0) or 0.0
            if w <= 0 or d not in dim_scores[m]:
                continue
            s0 = dim_scores[m][d]
            alpha = max(0.0, min(1.0, imputed_weight_frac.get(m, {}).get(d, 0.0)))
            meta = dim_meta.get(d)
            if meta and alpha > 0:
                mu, sd = float(meta["z_mu"]), float(meta["z_sd"])
                z0 = inv_logistic_compress(s0, mu, sd)
                lo_num += w * logistic_compress(z0 - delta_sigma * alpha, mu, sd)
                hi_num += w * logistic_compress(z0 + delta_sigma * alpha, mu, sd)
            else:
                lo_num += w * s0
                hi_num += w * s0
            den += w

        s_lo = lo_num / den if den > 0 else base_score
        s_hi = hi_num / den if den > 0 else base_score
        others = [v for om, v in baseline.items() if om != m]
        r_best = 1 + sum(1 for v in others if v > s_hi)
        r_worst = 1 + sum(1 for v in others if v > s_lo)
        out[m] = {
            "score": round(base_score, 2),
            "score_band": [round(s_lo, 1), round(s_hi, 1)],
            "rank_band": [r_best, r_worst],
        }
    return out


def sampling_uncertainty_bands(
    dim_scores: dict[str, dict[str, float]],
    dim_se: dict[str, dict[str, float]],
    dim_weights: dict[str, float],
    scale_params: dict[str, float],
    *,
    z_mult: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """Propagate finite-population dimension SEs through exact `inv_smooth_t` / `map_smooth_t`."""
    dims = list(dim_weights.keys())
    baseline: dict[str, float] = {}
    for m, dmap in dim_scores.items():
        num = sum(dim_weights[d] * dmap[d] for d in dims if d in dmap and (dim_weights[d] or 0) > 0)
        den = sum(dim_weights[d] for d in dims if d in dmap and (dim_weights[d] or 0) > 0)
        if den > 0:
            baseline[m] = num / den

    mid = float(scale_params.get("mid", 52.5))
    cap = float(scale_params.get("cap", 42.5))
    s = float(scale_params.get("s", 18.68))
    l_lim = float(scale_params.get("l_lim", 1.638))

    out: dict[str, dict[str, Any]] = {}
    for m, base_score in baseline.items():
        lo_num = hi_num = den = 0.0
        for d in dims:
            w = dim_weights.get(d, 0.0) or 0.0
            if w <= 0 or d not in dim_scores[m]:
                continue
            s0 = dim_scores[m][d]
            se = max(0.0, float(dim_se.get(d, {}).get(m, 0.0))) * z_mult
            if se > 0:
                z0 = inv_smooth_t(s0, mid=mid, cap=cap, s=s, l_lim=l_lim)
                lo_num += w * map_smooth_t(z0 - se, mid=mid, cap=cap, s=s, l_lim=l_lim)
                hi_num += w * map_smooth_t(z0 + se, mid=mid, cap=cap, s=s, l_lim=l_lim)
            else:
                lo_num += w * s0
                hi_num += w * s0
            den += w

        s_lo = lo_num / den if den > 0 else base_score
        s_hi = hi_num / den if den > 0 else base_score
        others = [v for om, v in baseline.items() if om != m]
        r_best = 1 + sum(1 for v in others if v > s_hi)
        r_worst = 1 + sum(1 for v in others if v > s_lo)
        out[m] = {
            "score": round(base_score, 2),
            "score_band": [round(s_lo, 1), round(s_hi, 1)],
            "rank_band": [r_best, r_worst],
        }
    return out
