"""Two-phase adaptive hybrid imputation isolated from cross-item leakage."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass


def adaptive_min_items(dim_total_items: int) -> int:
    """Scale sufficiency threshold with dimension size: <=5->2, <=8->3, 9+->4."""
    if dim_total_items <= 5:
        return 2
    if dim_total_items <= 8:
        return 3
    return 4


@dataclass(frozen=True)
class ImputedEntry:
    """Metadata record describing how a missing entry was imputed."""

    model: str
    item: str
    dimension: str | None
    value: float
    method: str
    observed_in_dim: int


def two_phase_hybrid_impute(
    norm_matrix: dict[str, dict[str, float]],
    candidates: list[str],
    item_to_dims: dict[str, list[str]],
    *,
    w_dim_full: float = 1.0,
    w_dim_sparse: float = 0.2,
) -> tuple[dict[str, dict[str, float]], list[ImputedEntry]]:
    """Impute missing item z-scores in two strict phases (pure read -> batch write).

    Phase 1 reads only the frozen raw normalized snapshot `_true_z` so imputed values
    never contaminate other imputed cells regardless of dictionary iteration order.
    """
    # Freeze raw normalized scores cleanly before any write occurs (finite entries only)
    cands = list(dict.fromkeys(candidates))
    true_z = {
        item: {
            m: float(v)
            for m, v in scores.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        }
        for item, scores in norm_matrix.items()
    }

    # Global model baseline across all observed items
    model_level: dict[str, float] = {}
    for m in cands:
        vals = [scores[m] for scores in true_z.values() if m in scores]
        model_level[m] = sum(vals) / len(vals) if vals else 0.0

    # Pre-index dimension -> items present in matrix
    dim_items: dict[str, list[str]] = defaultdict(list)
    for item in true_z:
        for dim in item_to_dims.get(item, []):
            dim_items[dim].append(item)

    plan: dict[tuple[str, str], float] = {}
    audit: list[ImputedEntry] = []

    for item in sorted(true_z.keys()):
        dims_for_item = item_to_dims.get(item) or []
        for m in cands:
            if m in true_z[item]:
                continue

            best_dim_mean: float | None = None
            best_n = 0
            best_dim: str | None = None
            for dim in dims_for_item:
                obs = [
                    true_z[other][m]
                    for other in dim_items.get(dim, [])
                    if other != item and m in true_z[other]
                ]
                if obs and len(obs) > best_n:
                    best_n = len(obs)
                    best_dim_mean = sum(obs) / len(obs)
                    best_dim = dim

            if best_dim_mean is None or best_dim is None:
                val = model_level[m]
                method = "global"
            else:
                need = adaptive_min_items(len(dim_items.get(best_dim, [])))
                w = w_dim_full if best_n >= need else w_dim_sparse
                val = w * best_dim_mean + (1.0 - w) * model_level[m]
                method = f"mix_{w:.1f}"

            plan[(item, m)] = val
            audit.append(
                ImputedEntry(
                    model=m,
                    item=item,
                    dimension=best_dim,
                    value=round(val, 6),
                    method=method,
                    observed_in_dim=best_n,
                )
            )

    filled = {item: dict(scores) for item, scores in true_z.items()}
    for (item, m), val in plan.items():
        filled[item][m] = val

    return filled, audit
