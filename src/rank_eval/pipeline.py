"""End-to-end deterministic evaluation pipeline."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .consistency import reorder_weights_by_coverage
from .impute import two_phase_hybrid_impute
from .normalize import logistic_compress, normalize_items, zstats
from .pareto import extract_pareto_frontier, normalize_cost_index
from .robustness import confidence_tier, perturbation_bands, spearman_rho
from .sanitize import SanitizeConfig, filter_records, select_preferred_tier


def run_evaluation(payload: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Run sanitization, normalization, imputation, scoring, robustness, and Pareto checks."""
    candidates: list[str] = list(config["candidates"])
    dimensions: list[str] = list(config["dimensions"])
    dim_weights: dict[str, float] = {d: float(config.get("dim_weights", {}).get(d, 1.0)) for d in dimensions}
    item_to_dims: dict[str, list[str]] = dict(config.get("item_to_dims", {}))
    item_weights: dict[str, float] = {
        k: float(v) for k, v in (config.get("item_weights") or {}).items()
    }

    san_raw = config.get("sanitize") or {}
    san_cfg = SanitizeConfig(
        hidden_ids=frozenset(san_raw.get("hidden_ids") or ()),
        block_doubtful=bool(san_raw.get("block_doubtful", True)),
        prefer_non_provisional=bool(san_raw.get("prefer_non_provisional", True)),
    )

    kept, dropped = filter_records(payload.get("records") or [], san_cfg)
    selected = select_preferred_tier(kept, san_cfg)

    raw_matrix: dict[str, dict[str, float]] = {}
    for (item, model), score in selected.items():
        if model in candidates:
            raw_matrix.setdefault(item, {})[model] = score

    norm_matrix = normalize_items(raw_matrix, candidates)
    filled_matrix, imputed_entries = two_phase_hybrid_impute(
        norm_matrix,
        candidates,
        item_to_dims,
    )

    dim_acc: dict[str, dict[str, float]] = {d: defaultdict(float) for d in dimensions}
    dim_den: dict[str, dict[str, float]] = {d: defaultdict(float) for d in dimensions}
    tot_w: dict[str, float] = {d: 0.0 for d in dimensions}
    eff_w: dict[str, dict[str, float]] = {}
    cov_reorder = bool(config.get("coverage_reorder", True))
    for d in dimensions:
        d_items = [it for it in filled_matrix if d in (item_to_dims.get(it) or ())]
        if cov_reorder:
            eff_w[d] = dict(reorder_weights_by_coverage(d_items, item_weights, norm_matrix, len(candidates)))
        else:
            eff_w[d] = {it: float(item_weights.get(it, 1.0)) for it in d_items if item_weights.get(it, 1.0) > 0}

    for item, scores in filled_matrix.items():
        dims_for_item = item_to_dims.get(item) or []
        for d in dims_for_item:
            if d not in dim_acc:
                continue
            w = float(eff_w.get(d, {}).get(item, 0.0))
            if w <= 0:
                continue
            tot_w[d] += w
            for m, z in scores.items():
                dim_acc[d][m] += w * z
                dim_den[d][m] += w

    dim_z = {
        d: {m: dim_acc[d][m] / dim_den[d][m] for m in dim_acc[d] if dim_den[d][m] > 0}
        for d in dimensions
    }

    dim_scores: dict[str, dict[str, float]] = {m: {} for m in candidates}
    dim_meta: dict[str, dict[str, float]] = {}
    for d in dimensions:
        present = [m for m in candidates if m in dim_z[d]]
        mu, sd = zstats([dim_z[d][m] for m in present])
        dim_meta[d] = {"z_mu": mu, "z_sd": sd}
        for m in present:
            dim_scores[m][d] = round(logistic_compress(dim_z[d][m], mu, sd), 2)

    # Track imputed weight fraction per (model, dim) for perturbation bands
    imp_w: dict[str, dict[str, float]] = {m: {d: 0.0 for d in dimensions} for m in candidates}
    for imp in imputed_entries:
        for d in item_to_dims.get(imp.item) or []:
            if d in imp_w[imp.model]:
                imp_w[imp.model][d] += float(eff_w.get(d, {}).get(imp.item, 0.0))

    imp_frac = {
        m: {d: (imp_w[m][d] / tot_w[d] if tot_w[d] > 0 else 0.0) for d in dimensions}
        for m in candidates
    }

    bands = perturbation_bands(dim_scores, dim_meta, dim_weights, imp_frac, delta_sigma=0.5)
    equal_scores = {
        m: sum(dim_scores[m][d] for d in dimensions if d in dim_scores[m]) / len(dimensions)
        for m in candidates
        if dim_scores[m]
    }
    base_scores = {m: bands[m]["score"] for m in bands}
    rho_eq = spearman_rho(base_scores, equal_scores)

    # Coverage stats per model
    total_items = len(filled_matrix) or 1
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
        "n_items": len(filled_matrix),
        "dropped_records": len(dropped),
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
