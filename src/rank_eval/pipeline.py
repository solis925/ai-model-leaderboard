"""End-to-end deterministic evaluation pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .equate import empirical_bayes_shrink, within_dim_equate
from .normalize import (
    calibrate_dynamic_scale,
    map_smooth_t,
    normalize_items,
    saturate_z,
)
from .pareto import extract_pareto_frontier, log_equate_costs, normalize_cost_index
from .robustness import confidence_tier, sampling_uncertainty_bands, spearman_rho
from .sanitize import SanitizeConfig, filter_records, select_preferred_tier


def run_evaluation(payload: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Run peak-tier sanitization, saturation, within-dim equating, EB shrinkage, and Pareto."""
    candidates: list[str] = list(config["candidates"])
    dimensions: list[str] = list(config["dimensions"])
    dim_weights: dict[str, float] = {
        d: float(config.get("dim_weights", {}).get(d, 1.0)) for d in dimensions
    }
    item_to_dims: dict[str, list[str]] = dict(config.get("item_to_dims", {}))
    item_weights: dict[str, float] = {
        k: float(v) for k, v in (config.get("item_weights") or {}).items()
    }

    san_raw = config.get("sanitize") or {}
    san_cfg = SanitizeConfig(
        hidden_ids=frozenset(san_raw.get("hidden_ids") or ()),
        block_doubtful=bool(san_raw.get("block_doubtful", True)),
        prefer_non_provisional=bool(san_raw.get("prefer_non_provisional", True)),
        tier_priority=tuple(san_raw.get("tier_priority") or SanitizeConfig().tier_priority),
    )

    kept, dropped = filter_records(payload.get("records") or [], san_cfg)
    selected = select_preferred_tier(kept, san_cfg)

    raw_matrix: dict[str, dict[str, float]] = {}
    for (item, model), score in selected.items():
        if model in candidates:
            raw_matrix.setdefault(item, {})[model] = score

    norm_matrix = normalize_items(raw_matrix, candidates)
    sat_z = {
        item: {m: saturate_z(v, limit=2.5) for m, v in scores.items()}
        for item, scores in norm_matrix.items()
    }

    z_mats: dict[str, dict[str, float]] = {}
    dim_se: dict[str, dict[str, float]] = {}
    kappas: dict[str, float] = {}
    for d in dimensions:
        d_items = [it for it in sat_z if d in (item_to_dims.get(it) or ())]
        eff = {
            it: float(item_weights.get(it, 1.0))
            for it in d_items
            if item_weights.get(it, 1.0) > 0
        }
        active_items = [it for it in d_items if it in eff]
        obs_z, offsets, cov_ratio = within_dim_equate(active_items, sat_z, eff, candidates)
        dz, dse, kappa = empirical_bayes_shrink(
            active_items,
            sat_z,
            offsets,
            obs_z,
            cov_ratio,
            eff,
            candidates,
            kappa=config.get("within_shrink", "emp"),
        )
        z_mats[d] = dz
        dim_se[d] = dse
        kappas[d] = kappa

    all_az = [abs(z_mats[d][m]) for d in dimensions for m in z_mats[d]]
    scale_params = calibrate_dynamic_scale(all_az, mid=52.5, cap=42.5)
    dim_scores: dict[str, dict[str, float]] = {m: {} for m in candidates}
    for d in dimensions:
        for m, z in z_mats[d].items():
            dim_scores[m][d] = round(map_smooth_t(z, **scale_params), 2)

    bands = sampling_uncertainty_bands(dim_scores, dim_se, dim_weights, scale_params, z_mult=1.0)
    equal_scores = {
        m: sum(dim_scores[m][d] for d in dimensions if d in dim_scores[m]) / len(dimensions)
        for m in candidates
        if dim_scores[m]
    }
    base_scores = {m: bands[m]["score"] for m in bands}
    rho_eq = spearman_rho(base_scores, equal_scores)

    # Coverage stats per model
    total_items = len(norm_matrix) or 1
    if payload.get("costs_by_source"):
        cost_data, _ = log_equate_costs(payload["costs_by_source"], candidates)
    else:
        cost_data = normalize_cost_index(payload.get("costs") or {}, candidates)
    pareto_pts = [
        {"model": m, "x": cost_data[m], "y": base_scores[m]}
        for m in candidates
        if m in cost_data and m in base_scores
    ]
    frontier = set(extract_pareto_frontier(pareto_pts))

    ranked = sorted(candidates, key=lambda m: (-base_scores.get(m, 0.0), m))
    results: list[dict[str, Any]] = []
    for idx, m in enumerate(ranked, 1):
        obs_cnt = sum(1 for scores in norm_matrix.values() if m in scores)
        cov_pct = round(obs_cnt / total_items * 100.0, 1)
        row: dict[str, Any] = {
            "rank": idx,
            "model": m,
            "score": base_scores.get(m),
            "dimensions": dim_scores.get(m, {}),
            "confidence": confidence_tier(cov_pct),
            "score_band": bands.get(m, {}).get("score_band"),
            "rank_band": bands.get(m, {}).get("rank_band"),
        }
        if m in cost_data:
            row["cost_index"] = cost_data[m]
            row["pareto_frontier"] = m in frontier
        results.append(row)

    return {
        "n_models": len(results),
        "n_items": len(norm_matrix),
        "dropped_records": len(dropped),
        "scale_params": scale_params,
        "kappas": kappas,
        "spearman_vs_equal": round(rho_eq, 4) if rho_eq is not None else None,
        "leaderboard": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Rank-Consistency Eval on JSON inputs.")
    parser.add_argument("--data", required=True, help="Path to evaluation records JSON.")
    parser.add_argument("--config", required=True, help="Path to evaluation config JSON.")
    args = parser.parse_args()

    payload = json.loads(Path(args.data).read_text(encoding="utf-8"))
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = run_evaluation(payload, cfg)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
