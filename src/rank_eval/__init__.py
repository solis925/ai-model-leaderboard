"""Rank-Consistency Eval: decoupled multi-dimension evaluation & robustness engine."""

from .consistency import (
    assign_rank_weights,
    reorder_weights_by_coverage,
    top_weighted_rank_consistency,
)
from .impute import adaptive_min_items, two_phase_hybrid_impute
from .normalize import logistic_compress, normalize_items, zstats
from .pareto import extract_pareto_frontier, normalize_cost_index
from .pipeline import run_evaluation
from .robustness import confidence_tier, perturbation_bands, spearman_rho, topk_overlap
from .sanitize import DroppedRecord, SanitizeConfig, filter_records, select_preferred_tier

__all__ = [
    "DroppedRecord",
    "SanitizeConfig",
    "adaptive_min_items",
    "assign_rank_weights",
    "confidence_tier",
    "extract_pareto_frontier",
    "filter_records",
    "logistic_compress",
    "normalize_cost_index",
    "normalize_items",
    "perturbation_bands",
    "reorder_weights_by_coverage",
    "run_evaluation",
    "select_preferred_tier",
    "spearman_rho",
    "top_weighted_rank_consistency",
    "topk_overlap",
    "two_phase_hybrid_impute",
    "zstats",
]
