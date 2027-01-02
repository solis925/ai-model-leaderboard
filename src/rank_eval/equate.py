"""Within-dimension two-way equating and Empirical Bayes shrinkage (zero cross-dim imputation)."""

from __future__ import annotations

import math

from .normalize import zstats


def _pos_weight(eff_weights: dict[str, float], item: str) -> float:
    w = float(eff_weights.get(item, 0.0))
    return w if (math.isfinite(w) and w > 0.0) else 0.0


def _finite_val(sz: dict[str, float], model: str) -> float | None:
    if model not in sz:
        return None
    v = sz[model]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def within_dim_equate(
    dim_items: list[str],
    sat_z: dict[str, dict[str, float]],
    eff_weights: dict[str, float],
    candidates: list[str],
    *,
    n_iter: int = 30,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Estimate item difficulty offsets inside one dimension without cross-dim imputation."""
    items = list(dict.fromkeys(dim_items))
    cands = list(dict.fromkeys(candidates))
    weights = {it: _pos_weight(eff_weights, it) for it in items}
    tot_w = sum(weights.values())
    offsets = {it: 0.0 for it in items}
    if len(items) >= 2 and cands:
        alpha = {m: 0.0 for m in cands}
        for _ in range(max(0, int(n_iter))):
            for it in items:
                sz = sat_z.get(it, {})
                pres = [m for m in cands if _finite_val(sz, m) is not None]
                offsets[it] = sum(alpha[m] for m in pres) / len(pres) if pres else 0.0
            new_a: dict[str, float] = {}
            obs_ms: list[str] = []
            for m in cands:
                num = den = 0.0
                for it in items:
                    w = weights[it]
                    if w <= 0.0:
                        continue
                    v = _finite_val(sat_z.get(it, {}), m)
                    if v is not None:
                        num += w * (v + offsets[it])
                        den += w
                if den > 0.0:
                    new_a[m] = num / den
                    obs_ms.append(m)
                else:
                    new_a[m] = 0.0
            mu_a = sum(new_a[m] for m in obs_ms) / len(obs_ms) if obs_ms else 0.0
            max_d = 0.0
            for m in obs_ms:
                new_a[m] -= mu_a
                max_d = max(max_d, abs(new_a[m] - alpha[m]))
            alpha = new_a
            if max_d < 1e-7:
                break
        for it in items:
            sz = sat_z.get(it, {})
            pres = [m for m in cands if _finite_val(sz, m) is not None]
            offsets[it] = sum(alpha[m] for m in pres) / len(pres) if pres else 0.0

    obs_z: dict[str, float] = {}
    cov_ratio: dict[str, float] = {}
    for m in cands:
        num = den = 0.0
        for it in items:
            w = weights[it]
            if w <= 0.0:
                continue
            v = _finite_val(sat_z.get(it, {}), m)
            if v is not None:
                num += w * (v + offsets[it])
                den += w
        if den > 0.0:
            obs_z[m] = num / den
        cov_ratio[m] = (den / tot_w) if tot_w > 0.0 else 0.0
    return obs_z, offsets, cov_ratio


def empirical_bayes_shrink(
    dim_items: list[str],
    sat_z: dict[str, dict[str, float]],
    offsets: dict[str, float],
    obs_z: dict[str, float],
    cov_ratio: dict[str, float],
    eff_weights: dict[str, float],
    candidates: list[str],
    *,
    kappa: float | str = "emp",
) -> tuple[dict[str, float], dict[str, float], float]:
    """Apply Empirical Bayes shrinkage and finite-population sampling SE within a dimension."""
    items = [it for it in dict.fromkeys(dim_items) if _pos_weight(eff_weights, it) > 0.0]
    pres = [m for m in dict.fromkeys(candidates) if m in obs_z and math.isfinite(obs_z[m])]
    if not pres:
        return {}, {}, 0.0

    if kappa == "emp":
        mu_r = sum(obs_z[m] for m in pres) / len(pres)
        var_m = sum((obs_z[m] - mu_r) ** 2 for m in pres) / len(pres)
        errs = [
            (v + offsets.get(it, 0.0) - obs_z[m])
            for it in items
            for m in pres
            if (v := _finite_val(sat_z.get(it, {}), m)) is not None
        ]
        var_e = (sum(e * e for e in errs) / len(errs)) if errs else 0.0
        k_val = max(0.05, min(0.35, var_e / (max(1, len(items)) * max(var_m, 1e-6))))
    elif isinstance(kappa, str):
        raise ValueError(f"Unsupported kappa mode: {kappa!r}")
    else:
        raw_k = float(kappa or 0.0)
        k_val = max(0.0, raw_k) if math.isfinite(raw_k) else 0.0

    mu0, sd0 = zstats([obs_z[m] for m in pres])
    shrunk: dict[str, float] = {}
    for m in pres:
        z0 = (obs_z[m] - mu0) / sd0
        if k_val > 0:
            p = cov_ratio.get(m, 0.0)
            denom = p + k_val * (1.0 - p)
            lam = (p / denom) if denom > 0 else 0.0
            shrunk[m] = lam * z0
        else:
            shrunk[m] = z0

    mu, sd = zstats([shrunk[m] for m in pres])
    dim_z = {m: (shrunk[m] - mu) / sd for m in pres}

    dim_se: dict[str, float] = {}
    for m in pres:
        ratio = cov_ratio.get(m, 0.0)
        obs_its = [it for it in items if _finite_val(sat_z.get(it, {}), m) is not None]
        if len(obs_its) >= 2 and ratio < 1.0 - 1e-6:
            ws = [_pos_weight(eff_weights, it) for it in obs_its]
            sw = sum(ws)
            if sw <= 0.0:
                dim_se[m] = 0.0
                continue
            sw2 = sum(w * w for w in ws)
            var_i = (
                sum(
                    _pos_weight(eff_weights, it)
                    * ((float(sat_z[it][m]) + offsets.get(it, 0.0) - obs_z[m]) ** 2)
                    for it in obs_its
                )
                / sw
            )
            se_raw = math.sqrt((sw2 / (sw * sw)) * var_i * max(0.0, 1.0 - ratio))
            dim_se[m] = se_raw / (sd0 or 1.0)
        else:
            dim_se[m] = 0.0

    return dim_z, dim_se, round(k_val, 3)
