"""Static robustness checks: tie-aware Spearman rho, Top-K overlap, and perturbation bands."""

from __future__ import annotations

import math
from typing import Any

from .normalize import inv_smooth_t, logistic_compress, map_smooth_t


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _avg_ranks(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(
        ((k, float(v)) for k, v in values.items() if _is_finite_num(v)),
        key=lambda kv: (-kv[1], kv[0]),
    )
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
    common = [
        k
        for k in scores_a
        if k in scores_b and _is_finite_num(scores_a[k]) and _is_finite_num(scores_b[k])
    ]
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
        return 1.0 if (da <= 1e-12 and db <= 1e-12) else 0.0
    return max(-1.0, min(1.0, num / den))


def topk_overlap(scores_a: dict[str, float], scores_b: dict[str, float], k: int = 10) -> int:
    """Count shared models among the top-k highest-scoring entries."""
    common = {
        m
        for m in scores_a
        if m in scores_b and _is_finite_num(scores_a[m]) and _is_finite_num(scores_b[m])
    }
    if not common or k <= 0:
        return 0
    k_eff = min(k, len(common))
    top_a = {
        m
        for m, _ in sorted(((m, float(scores_a[m])) for m in common), key=lambda x: (-x[1], x[0]))[
            :k_eff
        ]
    }
    top_b = {
        m
        for m, _ in sorted(((m, float(scores_b[m])) for m in common), key=lambda x: (-x[1], x[0]))[
            :k_eff
        ]
    }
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
        num = sum(
            dim_weights[d] * float(dmap[d])
            for d in dims
            if d in dmap and _is_finite_num(dmap[d]) and (dim_weights[d] or 0) > 0
        )
        den = sum(
            dim_weights[d]
            for d in dims
            if d in dmap and _is_finite_num(dmap[d]) and (dim_weights[d] or 0) > 0
        )
        if den > 0:
            baseline[m] = num / den

    out: dict[str, dict[str, Any]] = {}
    for m, base_score in baseline.items():
        lo_num = hi_num = den = 0.0
        for d in dims:
            w = dim_weights.get(d, 0.0) or 0.0
            if w <= 0 or d not in dim_scores[m] or not _is_finite_num(dim_scores[m][d]):
                continue
            s0 = float(dim_scores[m][d])
            alpha = max(0.0, min(1.0, imputed_weight_frac.get(m, {}).get(d, 0.0)))
            meta = dim_meta.get(d)
            if meta and alpha > 0:
                mu = float(meta.get("z_mu", 0.0))
                sd = float(meta.get("z_sd", 1.0))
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
    if z_mult < 0:
        raise ValueError("z_mult must be non-negative")

    dims = list(dim_weights.keys())
    baseline: dict[str, float] = {}
    for m, dmap in dim_scores.items():
        num = sum(
            dim_weights[d] * float(dmap[d])
            for d in dims
            if d in dmap and _is_finite_num(dmap[d]) and (dim_weights[d] or 0) > 0
        )
        den = sum(
            dim_weights[d]
            for d in dims
            if d in dmap and _is_finite_num(dmap[d]) and (dim_weights[d] or 0) > 0
        )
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
            if w <= 0 or d not in dim_scores[m] or not _is_finite_num(dim_scores[m][d]):
                continue
            s0 = float(dim_scores[m][d])
            raw_se = dim_se.get(d, {}).get(m, 0.0)
            se = (max(0.0, float(raw_se)) * z_mult) if _is_finite_num(raw_se) else 0.0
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


def _weighted_composite(
    dim_scores: dict[str, dict[str, float]],
    weights: dict[str, float],
) -> dict[str, float]:
    dims = [d for d, w in weights.items() if _is_finite_num(w) and float(w) > 0.0]
    out: dict[str, float] = {}
    for model, dmap in dim_scores.items():
        num = 0.0
        den = 0.0
        for d in dims:
            val = dmap.get(d)
            if _is_finite_num(val):
                w = float(weights[d])
                num += w * float(val)
                den += w
        if den > 0.0:
            out[model] = num / den
    return out


def evaluate_preset_sensitivity(
    dim_scores: dict[str, dict[str, float]],
    baseline_weights: dict[str, float],
    presets: dict[str, dict[str, float]],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Evaluate ranking stability across named scenario weight presets vs a baseline.

    Computes tie-aware Spearman rank correlation and Top-K overlap against the baseline
    alongside a symmetric pairwise Spearman matrix across all scenarios.
    """
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    base_scores = _weighted_composite(dim_scores, baseline_weights)
    scenarios: dict[str, dict[str, float]] = {"baseline": base_scores}
    preset_rankings: dict[str, list[str]] = {}
    rho_vs_base: dict[str, float | None] = {}
    topk_vs_base: dict[str, int] = {}
    top1_model: dict[str, str | None] = {}

    for name, w_map in presets.items():
        p_scores = _weighted_composite(dim_scores, w_map)
        scenarios[name] = p_scores
        ordered = [m for m, _ in sorted(p_scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        preset_rankings[name] = ordered
        top1_model[name] = ordered[0] if ordered else None
        rho = spearman_rho(base_scores, p_scores)
        rho_vs_base[name] = round(rho, 4) if rho is not None else None
        topk_vs_base[name] = topk_overlap(base_scores, p_scores, k=top_k)

    names = list(scenarios.keys())
    pairwise: dict[str, dict[str, float | None]] = {n: {} for n in names}
    for i, na in enumerate(names):
        for j, nb in enumerate(names):
            if i == j:
                pairwise[na][nb] = 1.0 if len(scenarios[na]) >= 3 else None
            elif j > i:
                r = spearman_rho(scenarios[na], scenarios[nb])
                val = round(r, 4) if r is not None else None
                pairwise[na][nb] = val
                pairwise[nb][na] = val

    valid_rhos = [(n, r) for n, r in rho_vs_base.items() if r is not None]
    if valid_rhos:
        min_name, min_rho = min(valid_rhos, key=lambda item: (item[1], item[0]))
        mean_rho = round(sum(r for _, r in valid_rhos) / len(valid_rhos), 4)
    else:
        min_name, min_rho, mean_rho = None, None, None

    return {
        "top_k": top_k,
        "spearman_vs_baseline": rho_vs_base,
        "topk_overlap_vs_baseline": topk_vs_base,
        "top1_model": top1_model,
        "preset_rankings": preset_rankings,
        "pairwise_spearman": pairwise,
        "summary": {
            "min_rho_vs_baseline": min_rho,
            "mean_rho_vs_baseline": mean_rho,
            "most_divergent_preset": min_name,
        },
    }
