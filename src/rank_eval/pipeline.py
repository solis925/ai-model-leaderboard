"""End-to-end deterministic evaluation pipeline."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

from .equate import empirical_bayes_shrink, within_dim_equate
from .normalize import (
    calibrate_dynamic_scale,
    map_smooth_t,
    normalize_items,
    saturate_z,
)
from .pareto import (
    extract_pareto_frontier,
    extract_speed_frontier,
    find_dual_frontier_sweetspots,
    log_equate_costs,
    log_equate_latency,
    normalize_cost_index,
)
from .robustness import (
    confidence_tier,
    evaluate_preset_sensitivity,
    sampling_uncertainty_bands,
    spearman_rho,
)
from .sanitize import SanitizeConfig, filter_records, select_preferred_tier


def run_evaluation(payload: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Run peak-tier sanitization, saturation, within-dim equating, EB shrinkage, and Pareto."""
    candidates: list[str] = list(dict.fromkeys(config["candidates"]))
    dimensions: list[str] = list(dict.fromkeys(config["dimensions"]))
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
    equal_scores: dict[str, float] = {}
    for m in candidates:
        vals = [dim_scores[m][d] for d in dimensions if d in dim_scores[m]]
        if vals:
            equal_scores[m] = sum(vals) / len(vals)
    base_scores = {m: bands[m]["score"] for m in bands}
    rho_eq = spearman_rho(base_scores, equal_scores)

    # Cost, speed, and dual-frontier extraction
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

    if payload.get("latencies_by_source"):
        lat_raw = log_equate_latency(payload["latencies_by_source"], candidates=candidates)
        latency_data: dict[str, float] = lat_raw if isinstance(lat_raw, dict) else lat_raw[0]
    else:
        latency_data = normalize_cost_index(payload.get("latencies") or {}, candidates)
    speed_frontier = set(
        extract_speed_frontier(candidates, base_scores, latency_data, lower_is_better=True)
    )

    raw_tp = payload.get("throughput") or {}
    throughput_data = {
        m: round(float(v), 2)
        for m, v in raw_tp.items()
        if (
            m in candidates
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v > 0
        )
    }
    tp_frontier = set(
        extract_speed_frontier(candidates, base_scores, throughput_data, lower_is_better=False)
    )

    dual_summary: dict[str, Any] | None = None
    dual_set: set[str] = set()
    if cost_data and latency_data:
        dual_summary = find_dual_frontier_sweetspots(
            candidates, base_scores, cost_data, latency_data, lower_latency_is_better=True
        )
        dual_set = set(dual_summary["dual_frontier"])

    ranked = sorted(
        candidates,
        key=lambda m: (-base_scores[m] if m in base_scores else math.inf, m),
    )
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
        if m in latency_data:
            row["latency_index"] = latency_data[m]
            row["speed_frontier"] = m in speed_frontier
        if m in throughput_data:
            row["throughput"] = throughput_data[m]
            row["throughput_frontier"] = m in tp_frontier
        if dual_summary is not None and m in cost_data and m in latency_data:
            row["dual_frontier"] = m in dual_set
        results.append(row)

    output: dict[str, Any] = {
        "n_models": len(results),
        "n_items": len(norm_matrix),
        "dropped_records": len(dropped),
        "scale_params": scale_params,
        "kappas": kappas,
        "spearman_vs_equal": round(rho_eq, 4) if rho_eq is not None else None,
        "leaderboard": results,
    }
    if dual_summary is not None:
        output["dual_frontier"] = dual_summary
    if config.get("presets"):
        output["preset_sensitivity"] = evaluate_preset_sensitivity(
            dim_scores,
            dim_weights,
            config["presets"],
            top_k=min(5, max(1, len(candidates))),
        )
    return output


def _package_version() -> str:
    try:
        return metadata.version("rank-consistency-eval")
    except metadata.PackageNotFoundError:
        return "0.3.0"


def _frontier_tag(row: dict[str, Any]) -> str:
    if row.get("dual_frontier"):
        return "Dual"
    tags: list[str] = []
    if row.get("pareto_frontier"):
        tags.append("Cost")
    if row.get("speed_frontier"):
        tags.append("Speed")
    if row.get("throughput_frontier"):
        tags.append("Tok/s")
    return "+".join(tags) if tags else "-"


def format_leaderboard(
    result: dict[str, Any],
    fmt: str = "json",
    *,
    top: int | None = None,
) -> str:
    """Serialize an evaluation result to ``json``, ``markdown``, or ``csv`` (stdlib only)."""
    if top is not None and top <= 0:
        raise ValueError("top must be a positive integer")
    rows = list(result.get("leaderboard") or [])
    if top is not None:
        rows = rows[:top]

    fmt_norm = fmt.strip().lower()
    if fmt_norm == "json":
        payload = dict(result)
        payload["leaderboard"] = rows
        return json.dumps(payload, ensure_ascii=False, indent=2)

    has_cost = any("cost_index" in r for r in rows)
    has_lat = any("latency_index" in r for r in rows)
    has_tp = any("throughput" in r for r in rows)
    has_frontier = any(
        k in r
        for r in rows
        for k in ("pareto_frontier", "speed_frontier", "throughput_frontier", "dual_frontier")
    )

    if fmt_norm == "markdown":
        summary = (
            f"Models: {result.get('n_models', len(rows))} | "
            f"Items: {result.get('n_items', 0)} | "
            f"Dropped: {result.get('dropped_records', 0)} | "
            f"Spearman vs Equal: {result.get('spearman_vs_equal')}"
        )
        lines = [summary, ""]
        headers = ["Rank", "Model", "Score", "Band", "Conf"]
        if has_cost:
            headers.append("Cost")
        if has_lat:
            headers.append("Latency")
        if has_tp:
            headers.append("Tok/s")
        if has_frontier:
            headers.append("Frontier")
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for r in rows:
            score_s = f"{r['score']:.2f}" if r.get("score") is not None else "N/A"
            band = r.get("score_band")
            band_s = f"[{band[0]:.1f}, {band[1]:.1f}]" if isinstance(band, list) else "-"
            cells = [
                str(r.get("rank", "")),
                str(r.get("model", "")),
                score_s,
                band_s,
                r.get("confidence", "-"),
            ]
            if has_cost:
                cells.append(f"{r['cost_index']:.2f}x" if "cost_index" in r else "-")
            if has_lat:
                cells.append(f"{r['latency_index']:.2f}x" if "latency_index" in r else "-")
            if has_tp:
                cells.append(f"{r['throughput']:.1f}" if "throughput" in r else "-")
            if has_frontier:
                cells.append(_frontier_tag(r))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    if fmt_norm == "csv":
        dim_keys = sorted({d for r in rows for d in (r.get("dimensions") or {})})
        fieldnames = ["rank", "model", "score", "score_lo", "score_hi", "confidence"]
        if has_cost:
            fieldnames.extend(["cost_index", "pareto_frontier"])
        if has_lat:
            fieldnames.extend(["latency_index", "speed_frontier"])
        if has_tp:
            fieldnames.extend(["throughput", "throughput_frontier"])
        if any("dual_frontier" in r for r in rows):
            fieldnames.append("dual_frontier")
        fieldnames.extend(dim_keys)

        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            band = r.get("score_band") or [None, None]
            flat: dict[str, Any] = {
                "rank": r.get("rank"),
                "model": r.get("model"),
                "score": r.get("score"),
                "score_lo": band[0] if len(band) >= 2 else None,
                "score_hi": band[1] if len(band) >= 2 else None,
                "confidence": r.get("confidence"),
            }
            for k in (
                "cost_index",
                "pareto_frontier",
                "latency_index",
                "speed_frontier",
                "throughput",
                "throughput_frontier",
                "dual_frontier",
            ):
                if k in fieldnames:
                    flat[k] = r.get(k)
            dims = r.get("dimensions") or {}
            for d in dim_keys:
                flat[d] = dims.get(d)
            writer.writerow(flat)
        return buf.getvalue().rstrip("\r\n")

    raise ValueError(f"Unsupported format: {fmt!r}. Expected one of: json, markdown, csv")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rank-eval",
        description="Run Rank-Consistency Eval on JSON inputs.",
    )
    parser.add_argument("--data", required=True, help="Path to evaluation records JSON.")
    parser.add_argument("--config", required=True, help="Path to evaluation config JSON.")
    parser.add_argument(
        "--format",
        choices=("json", "markdown", "csv"),
        default="json",
        help="Output serialization format (default: json).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Limit output leaderboard to top N models.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output file path (UTF-8). Writes to stdout when omitted.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_package_version()}",
    )
    args = parser.parse_args(argv)
    if args.top is not None and args.top <= 0:
        parser.error("--top must be a positive integer")

    payload = json.loads(Path(args.data).read_text(encoding="utf-8"))
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = run_evaluation(payload, cfg)
    rendered = format_leaderboard(out, fmt=args.format, top=args.top)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
