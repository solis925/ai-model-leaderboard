"""Rank-Consistency Eval: decoupled multi-dimension evaluation & robustness engine."""

from .consistency import (
    assign_rank_weights,
    minranks_desc,
    reorder_weights_by_coverage,
    top_weighted_rank_consistency,
)
from .equate import empirical_bayes_shrink, within_dim_equate
from .impute import adaptive_min_items, two_phase_hybrid_impute
from .normalize import (
    calibrate_dynamic_scale,
    inv_smooth_t,
    logistic_compress,
    map_smooth_t,
    normalize_items,
    saturate_z,
    zstats,
)
from .pareto import (
    DEFAULT_TIER_RANK,
    extract_pareto_frontier,
    filter_peak_tier_costs,
    log_equate_costs,
    normalize_cost_index,
)
from .pipeline import run_evaluation
from .robustness import (
    confidence_tier,
    perturbation_bands,
    sampling_uncertainty_bands,
    spearman_rho,
    topk_overlap,
)
from .sanitize import DroppedRecord, SanitizeConfig, filter_records, select_preferred_tier

__all__ = [
    "DEFAULT_TIER_RANK",
    "DroppedRecord",
    "SanitizeConfig",
    "adaptive_min_items",
    "assign_rank_weights",
    "calibrate_dynamic_scale",
    "confidence_tier",
    "empirical_bayes_shrink",
    "extract_pareto_frontier",
    "filter_peak_tier_costs",
    "filter_records",
    "inv_smooth_t",
    "log_equate_costs",
    "logistic_compress",
    "map_smooth_t",
    "minranks_desc",
    "normalize_cost_index",
    "normalize_items",
    "perturbation_bands",
    "reorder_weights_by_coverage",
    "run_evaluation",
    "sampling_uncertainty_bands",
    "saturate_z",
    "select_preferred_tier",
    "spearman_rho",
    "top_weighted_rank_consistency",
    "topk_overlap",
    "two_phase_hybrid_impute",
    "within_dim_equate",
    "zstats",
]
