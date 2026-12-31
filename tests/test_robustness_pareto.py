"""Tests for Spearman robustness, perturbation bands, Cost Index, and Pareto frontier."""

import pytest

from rank_eval.pareto import (
    extract_pareto_frontier,
    filter_peak_tier_costs,
    log_equate_costs,
    normalize_cost_index,
)
from rank_eval.robustness import confidence_tier, perturbation_bands, spearman_rho, topk_overlap


def test_filter_peak_tier_and_huber_equate():
    tiered = {
        "agent": {"Opus": ("high", 2.45), "Astra": ("max", 12.0)},
        "webdev": {"Opus": ("max", 12.97), "Astra": ("max", 9.57)},
    }
    filtered = filter_peak_tier_costs(tiered)
    assert "Opus" not in filtered["agent"]
    assert filtered["webdev"]["Opus"] == pytest.approx(12.97)
    assert filtered["agent"]["Astra"] == pytest.approx(12.0)

    # Extreme outlier on one source should be strongly downweighted by Huber-IRLS
    rel, _ = log_equate_costs(
        {
            "s1": {"A": 2.0, "B": 1.0, "C": 0.5},
            "s2": {"A": 2.0, "B": 1.0, "C": 0.5},
            "s3": {"A": 2.0, "B": 1.0, "C": 0.5},
            "s4": {"A": 20.0, "B": 1.0, "C": 0.5},
        }
    )
    assert rel["A"] < 3.0


def test_spearman_ties_and_topk_overlap():
    a = {"A": 90.0, "B": 80.0, "C": 80.0, "D": 60.0}
    b = {"A": 95.0, "B": 85.0, "C": 75.0, "D": 50.0}
    rho = spearman_rho(a, b)
    assert rho is not None and 0.85 <= rho <= 1.0
    assert topk_overlap(a, b, k=2) == 2


def test_perturbation_zero_width_when_no_missingness_and_monotonic_delta():
    dim_scores = {
        "M1": {"D1": 85.0, "D2": 80.0},
        "M2": {"D1": 70.0, "D2": 72.0},
        "M3": {"D1": 60.0, "D2": 58.0},
    }
    dim_meta = {"D1": {"z_mu": 0.0, "z_sd": 1.0}, "D2": {"z_mu": 0.0, "z_sd": 1.0}}
    weights = {"D1": 2.0, "D2": 1.0}
    imp_frac = {
        "M1": {"D1": 0.0, "D2": 0.0},
        "M2": {"D1": 0.5, "D2": 0.25},
        "M3": {"D1": 0.0, "D2": 0.0},
    }
    b_half = perturbation_bands(dim_scores, dim_meta, weights, imp_frac, delta_sigma=0.5)
    b_full = perturbation_bands(dim_scores, dim_meta, weights, imp_frac, delta_sigma=1.0)

    assert b_half["M1"]["score_band"][0] == b_half["M1"]["score_band"][1]
    assert b_half["M1"]["rank_band"] == [1, 1]

    w_half = b_half["M2"]["score_band"][1] - b_half["M2"]["score_band"][0]
    w_full = b_full["M2"]["score_band"][1] - b_full["M2"]["score_band"][0]
    assert w_half > 0
    assert w_full > w_half
    assert confidence_tier(98.0) == "H"
    assert confidence_tier(88.0) == "M"
    assert confidence_tier(72.0) == "L"


def test_relative_cost_index_and_pareto_dominance():
    costs = {"A": 0.5, "B": 1.0, "C": 2.0, "Bad": -1.0}
    idx = normalize_cost_index(costs, ["A", "B", "C", "Bad"])
    assert idx["B"] == pytest.approx(1.0)
    assert idx["A"] == pytest.approx(0.5)
    assert idx["C"] == pytest.approx(2.0)
    assert "Bad" not in idx

    pts = [
        {"model": "CheapLow", "x": 0.2, "y": 40.0},
        {"model": "Dominated", "x": 0.5, "y": 35.0},
        {"model": "SweetSpot", "x": 0.6, "y": 78.0},
        {"model": "Flagship", "x": 2.0, "y": 85.0},
        {"model": "Overpriced", "x": 8.0, "y": 84.0},
    ]
    assert extract_pareto_frontier(pts) == ["CheapLow", "SweetSpot", "Flagship"]
