"""Normalized relative cost/latency scaling and 2D Pareto frontier extraction."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_TIER_RANK: dict[str, int] = {
    "max": 6,
    "xhigh": 5,
    "persistent": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
    "default": 0,
}


def filter_peak_tier_costs(
    by_board_tiered: dict[str, dict[str, tuple[str | int, float]]],
    tier_rank: dict[str, int] | None = None,
) -> dict[str, dict[str, float]]:
    """Keep only each model's peak reasoning tier across sub-boards before log equating.

    Prevents lower/unlabeled tiers (e.g., ``high``/``medium``/``default``) from diluting
    peak ``max`` task costs when a source lacks full-tier coverage on every sub-board.
    """
    rank_map = tier_rank if tier_rank is not None else DEFAULT_TIER_RANK

    def _rank(t: str | int) -> int:
        if isinstance(t, int) and not isinstance(t, bool):
            return t
        return rank_map.get(str(t).strip().lower(), 0)

    peak: dict[str, int] = {}
    for board in by_board_tiered.values():
        for model, (tier, cost) in board.items():
            if cost is None or isinstance(cost, bool) or cost <= 0 or not math.isfinite(cost):
                continue
            r = _rank(tier)
            if model not in peak or r > peak[model]:
                peak[model] = r

    out: dict[str, dict[str, float]] = {}
    for board_name, board in by_board_tiered.items():
        kept = {
            model: float(cost)
            for model, (tier, cost) in board.items()
            if (
                cost is not None
                and not isinstance(cost, bool)
                and cost > 0
                and math.isfinite(cost)
                and _rank(tier) == peak[model]
            )
        }
        if kept:
            out[board_name] = kept
    return out


def normalize_cost_index(
    costs: dict[str, float],
    candidates: list[str] | None = None,
) -> dict[str, float]:
    """Scale positive per-model costs relative to the pool median (`1.0x`)."""
    pool = set(candidates) if candidates is not None else None
    valid = {
        m: float(v)
        for m, v in costs.items()
        if (
            (pool is None or m in pool)
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and v > 0
            and math.isfinite(v)
        )
    }
    if not valid:
        return {}
    med = statistics.median(valid.values())
    if med <= 0:
        return {}
    return {m: round(v / med, 4) for m, v in valid.items()}


def _is_finite_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_positive_finite(val: object) -> bool:
    return _is_finite_number(val) and float(val) > 0.0


def _log_equate_huber(
    by_source: dict[str, dict[str, float]],
    candidates: list[str] | None = None,
    *,
    n_iter: int = 60,
    huber_delta: float = 0.5,
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, Any]]:
    """Shared two-way Huber-IRLS additive equating in log space centered at 1.0x median."""
    pool = set(candidates) if candidates is not None else None
    y: dict[str, dict[str, float]] = {}
    for src, vals in by_source.items():
        valid = {
            m: math.log(float(v))
            for m, v in vals.items()
            if (pool is None or m in pool) and _is_positive_finite(v)
        }
        if valid:
            y[src] = valid
    sources = list(y.keys())
    models = sorted({m for d in y.values() for m in d})
    if not sources or not models:
        empty_diag = {
            "equated_by_source": {},
            "source_biases": {},
            "iterations": 0,
            "converged": True,
            "max_delta": 0.0,
            "n_sources": 0,
            "n_models": 0,
        }
        return {}, {}, empty_diag

    def _huber_mean(vals: list[float], center: float) -> float:
        if not vals:
            return 0.0
        if not huber_delta or huber_delta <= 0:
            return sum(vals) / len(vals)
        cur = center
        for _ in range(5):
            num = 0.0
            den = 0.0
            for v in vals:
                r = abs(v - cur)
                w = 1.0 if r <= huber_delta else huber_delta / r
                num += w * v
                den += w
            cur = num / den if den else cur
        return cur

    alpha = {m: 0.0 for m in models}
    bias = {s: 0.0 for s in sources}
    iters_limit = max(0, int(n_iter))
    iters_used = 0
    last_max_d = 0.0
    converged = iters_limit == 0
    for step in range(1, iters_limit + 1):
        iters_used = step
        for s in sources:
            bias[s] = _huber_mean([y[s][m] - alpha[m] for m in y[s]], bias[s])
        new_a = {
            m: _huber_mean([y[s][m] - bias[s] for s in sources if m in y[s]], alpha[m])
            for m in models
        }
        med_a = statistics.median(new_a.values())
        max_d = 0.0
        for m in models:
            new_a[m] -= med_a
            max_d = max(max_d, abs(new_a[m] - alpha[m]))
        alpha = new_a
        last_max_d = max_d
        if max_d < 1e-8:
            converged = True
            break

    for s in sources:
        bias[s] = _huber_mean([y[s][m] - alpha[m] for m in y[s]], bias[s])

    def _safe_exp(v: float) -> float:
        return round(math.exp(max(-700.0, min(700.0, v))), 4)

    rel_index = {m: _safe_exp(alpha[m]) for m in models}
    eq_src = {s: {m: _safe_exp(y[s][m] - bias[s]) for m in y[s]} for s in sources}
    diag = {
        "equated_by_source": eq_src,
        "source_biases": {s: round(b, 6) for s, b in bias.items()},
        "iterations": iters_used,
        "converged": converged,
        "max_delta": round(last_max_d, 10),
        "n_sources": len(sources),
        "n_models": len(models),
    }
    return rel_index, eq_src, diag


def log_equate_costs(
    by_source: dict[str, dict[str, float]],
    candidates: list[str] | None = None,
    *,
    n_iter: int = 60,
    huber_delta: float = 0.5,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Two-way Huber-IRLS additive equating in log-cost space across heterogeneous benchmarks.

    Eliminates per-source baseline shifts caused by partial benchmark coverage,
    smoothly downweights extreme single-source cost outliers (`|residual| > huber_delta`),
    and normalizes equated per-model relative cost indices around the pool median (1.0x).
    """
    rel_cost, eq_src, _ = _log_equate_huber(
        by_source, candidates, n_iter=n_iter, huber_delta=huber_delta
    )
    return rel_cost, eq_src


def log_equate_latency(
    by_source: dict[str, dict[str, float]],
    huber_delta: float = 0.5,
    n_iter: int = 40,
    return_diagnostics: bool = False,
    *,
    candidates: list[str] | None = None,
) -> dict[str, float] | tuple[dict[str, float], dict[str, Any]]:
    """Equate multi-source per-task latencies in log space via Huber-IRLS to a 1.00x median.

    Args:
        by_source: Mapping of source name -> {model: positive_latency}.
        huber_delta: Huber residual transition threshold in log space (default 0.5).
        n_iter: Maximum alternating Huber-IRLS iterations (default 40).
        return_diagnostics: When True, return `(relative_latency, diagnostics_dict)`.
        candidates: Optional subset of models to include.
    """
    rel_latency, _, diag = _log_equate_huber(
        by_source, candidates, n_iter=n_iter, huber_delta=huber_delta
    )
    if return_diagnostics:
        return rel_latency, diag
    return rel_latency


def extract_pareto_frontier(
    points: list[dict[str, Any]],
    *,
    x_key: str = "x",
    y_key: str = "y",
) -> list[str]:
    """Identify non-dominated models minimizing `x_key` (cost) and maximizing `y_key` (score)."""
    valid: list[tuple[float, float, str]] = []
    for p in points:
        xv = p.get(x_key)
        yv = p.get(y_key)
        if (
            isinstance(xv, bool)
            or isinstance(yv, bool)
            or not isinstance(xv, (int, float))
            or not isinstance(yv, (int, float))
            or not math.isfinite(xv)
            or not math.isfinite(yv)
        ):
            continue
        valid.append((float(xv), float(yv), str(p["model"])))

    ordered = sorted(valid, key=lambda item: (item[0], -item[1], item[2]))
    best_y = -math.inf
    frontier: list[str] = []
    for _, y, model in ordered:
        if y > best_y:
            frontier.append(model)
            best_y = y
    return frontier


def _resolve_model_values(
    models: Sequence[str],
    values: Mapping[str, Any] | Sequence[Any],
    *,
    positive_only: bool = False,
) -> dict[str, float]:
    """Normalize either a dict or positional sequence into a validated `{model: float}` map."""
    is_map = isinstance(values, Mapping)
    out: dict[str, float] = {}
    for idx, raw_model in enumerate(models):
        model = str(raw_model)
        if model in out:
            continue
        if is_map:
            raw_val = values.get(model)
        elif idx < len(values):
            raw_val = values[idx]
        else:
            continue
        valid = _is_positive_finite(raw_val) if positive_only else _is_finite_number(raw_val)
        if valid:
            out[model] = float(raw_val)
    return out


def extract_speed_frontier(
    models: Sequence[str],
    scores: Mapping[str, Any] | Sequence[Any],
    metrics: Mapping[str, Any] | Sequence[Any],
    *,
    lower_is_better: bool = True,
) -> list[str]:
    """Extract the 2D Speed-vs-Intelligence Pareto frontier in O(N log N).

    Supports two complementary speed modes:
    - ``lower_is_better=True``: relative task latency / duration (lower is faster).
    - ``lower_is_better=False``: output throughput in ``tok/s`` (higher is faster).

    Entries with missing, boolean, non-finite, or non-positive speed metrics are ignored.
    """
    score_map = _resolve_model_values(models, scores, positive_only=False)
    metric_map = _resolve_model_values(models, metrics, positive_only=True)
    pts: list[tuple[float, float, str]] = []
    for m in dict.fromkeys(str(x) for x in models):
        if m in score_map and m in metric_map:
            key_x = metric_map[m] if lower_is_better else -metric_map[m]
            pts.append((key_x, score_map[m], m))

    ordered = sorted(pts, key=lambda item: (item[0], -item[1], item[2]))
    best_score = -math.inf
    frontier: list[str] = []
    for _, score, model in ordered:
        if score > best_score:
            frontier.append(model)
            best_score = score
    return frontier


def find_dual_frontier_sweetspots(
    models: Sequence[str],
    scores: Mapping[str, Any] | Sequence[Any],
    costs: Mapping[str, Any] | Sequence[Any],
    latencies: Mapping[str, Any] | Sequence[Any],
    *,
    lower_latency_is_better: bool = True,
) -> dict[str, Any]:
    """Find models standing on both Cost & Speed Pareto frontiers and median sweetspots.

    Gracefully skips missing, ``None``, boolean, non-finite, or non-positive entries.
    Returns a dictionary containing:
    - ``cost_frontier``: non-dominated models on (lower cost, higher score).
    - ``speed_frontier``: non-dominated models on (better latency/speed, higher score).
    - ``dual_frontier``: intersection of ``cost_frontier`` and ``speed_frontier`` (score desc).
    - ``median_sweetspots``: models with complete metrics outperforming pool medians on all
      three axes (score >= median, cost <= median, better-or-equal latency/speed).
    - ``gold_sweetspots``: intersection of ``dual_frontier`` and ``median_sweetspots``.
    - ``medians``: pool medians ``{"score", "cost", "latency"}`` (``None`` when empty).
    - ``n_evaluated``: count of models with complete valid ``(score, cost, latency)`` tuples.
    """
    unique_models = list(dict.fromkeys(str(m) for m in models))
    score_map = _resolve_model_values(models, scores, positive_only=False)
    cost_map = _resolve_model_values(models, costs, positive_only=True)
    lat_map = _resolve_model_values(models, latencies, positive_only=True)

    cost_frontier = extract_speed_frontier(
        unique_models, score_map, cost_map, lower_is_better=True
    )
    speed_frontier = extract_speed_frontier(
        unique_models, score_map, lat_map, lower_is_better=lower_latency_is_better
    )
    dual_set = set(cost_frontier) & set(speed_frontier)
    dual_frontier = sorted(dual_set, key=lambda m: (-score_map[m], m))

    complete = [m for m in unique_models if m in score_map and m in cost_map and m in lat_map]
    if not complete:
        return {
            "cost_frontier": cost_frontier,
            "speed_frontier": speed_frontier,
            "dual_frontier": dual_frontier,
            "median_sweetspots": [],
            "gold_sweetspots": [],
            "medians": {"score": None, "cost": None, "latency": None},
            "n_evaluated": 0,
        }

    med_score = statistics.median(score_map[m] for m in complete)
    med_cost = statistics.median(cost_map[m] for m in complete)
    med_lat = statistics.median(lat_map[m] for m in complete)

    def _speed_ok(m: str) -> bool:
        return lat_map[m] <= med_lat if lower_latency_is_better else lat_map[m] >= med_lat

    med_sweet = sorted(
        (
            m
            for m in complete
            if score_map[m] >= med_score and cost_map[m] <= med_cost and _speed_ok(m)
        ),
        key=lambda m: (-score_map[m], m),
    )
    gold_sweet = [m for m in dual_frontier if m in set(med_sweet)]

    return {
        "cost_frontier": cost_frontier,
        "speed_frontier": speed_frontier,
        "dual_frontier": dual_frontier,
        "median_sweetspots": med_sweet,
        "gold_sweetspots": gold_sweet,
        "medians": {
            "score": round(med_score, 4),
            "cost": round(med_cost, 4),
            "latency": round(med_lat, 4),
        },
        "n_evaluated": len(complete),
    }
