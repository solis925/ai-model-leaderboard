"""Tests for V2 item saturation, within-dim equating, EB shrinkage, and symmetric [10, 95] scale."""

import math

import pytest

from rank_eval.equate import empirical_bayes_shrink, within_dim_equate
from rank_eval.normalize import (
    calibrate_dynamic_scale,
    inv_smooth_t,
    map_smooth_t,
    normalize_items,
    saturate_z,
    zstats,
)
from rank_eval.pareto import log_equate_costs
from rank_eval.robustness import sampling_uncertainty_bands


def test_saturation_and_smooth_t_roundtrip():
    assert saturate_z(0.0) == 0.0
    assert -2.5 < saturate_z(-10.0) < saturate_z(-1.0) < saturate_z(1.0) < saturate_z(10.0) < 2.5

    params = calibrate_dynamic_scale([0.4, 0.9, 1.3, 1.65, 2.1], mid=52.5, cap=42.5)
    assert 1.2 <= params["l_lim"] <= 1.8
    vals = [map_smooth_t(z, **params) for z in (-4.0, -1.5, 0.0, 1.5, 4.0)]
    assert all(10.0 <= v <= 95.0 for v in vals)
    assert vals == sorted(vals)
    for z in (-2.4, -1.0, 0.0, 1.0, 2.4):
        s = map_smooth_t(z, **params)
        assert math.isclose(inv_smooth_t(s, **params), z, abs_tol=1e-5)


def test_within_dim_equating_and_empirical_bayes():
    models = ["M1", "M2", "M3", "M4"]
    dim_items = ["i1", "i2", "i3"]
    sat_z = {
        "i1": {"M1": 1.2, "M2": 0.4, "M3": -0.4, "M4": -1.2},
        "i2": {"M1": 0.8, "M2": -0.8},  # hard subset only tested on top models
        "i3": {"M1": 1.0, "M2": 0.2, "M3": -0.5, "M4": -0.7},
    }
    w = {"i1": 3.0, "i2": 2.0, "i3": 1.0}
    obs_z, offsets, cov = within_dim_equate(dim_items, sat_z, w, models)
    assert math.isclose(cov["M1"], 1.0)
    assert cov["M3"] < 1.0
    # Offsets shift M2 up relative to raw -0.8 because i2 lacks weaker M3/M4
    assert offsets["i2"] > 0.0

    dz, dse, kappa = empirical_bayes_shrink(dim_items, sat_z, offsets, obs_z, cov, w, models)
    assert 0.05 <= kappa <= 0.35
    assert dse["M1"] == 0.0
    assert dse["M3"] >= 0.0
    assert len(dz) == 4


def test_sampling_bands_and_log_equate_costs():
    dim_scores = {"M1": {"D1": 82.0}, "M2": {"D1": 65.0}, "M3": {"D1": 40.0}}
    dim_se = {"D1": {"M1": 0.0, "M2": 0.2, "M3": 0.0}}
    sp = {"mid": 52.5, "cap": 42.5, "s": 19.59, "l_lim": 1.562}
    bands = sampling_uncertainty_bands(dim_scores, dim_se, {"D1": 1.0}, sp)
    assert bands["M1"]["score_band"][0] == bands["M1"]["score_band"][1]
    assert bands["M2"]["score_band"][1] > bands["M2"]["score_band"][0]

    rel, _ = log_equate_costs(
        {
            "src_a": {"M1": 4.0, "M2": 2.0, "M3": 1.0},
            "src_b": {"M1": 8.0, "M2": 4.0},
        }
    )
    assert math.isclose(rel["M2"], 1.0, rel_tol=1e-3)
    assert math.isclose(rel["M1"] / rel["M3"], 4.0, rel_tol=1e-3)


def test_equate_and_normalize_edge_cases():
    # Empty, single-model, constant-score, and None/NaN values in normalize
    assert zstats([]) == (0.0, 1.0)
    assert zstats([42.0]) == (42.0, 1.0)
    assert zstats([5.0, 5.0, 5.0]) == (5.0, 1.0)
    raw = {
        "i_const": {"M1": 50.0, "M2": 50.0, "M3": None},  # type: ignore[dict-item]
        "i_single": {"M1": 80.0},
    }
    norm = normalize_items(raw, ["M1", "M1", "M2", "M3"])
    assert "i_single" not in norm
    assert norm["i_const"] == {"M1": 0.0, "M2": 0.0}

    with pytest.raises(ValueError):
        inv_smooth_t(52.5, s=0.0)

    # Disconnected bipartite graph in within_dim_equate stays finite & bounded
    sat_z = {
        "i1": {"M1": 1.0, "M2": -1.0},
        "i2": {"M1": 0.8, "M2": -0.8},
        "i3": {"M3": 1.2, "M4": -1.2},
        "i4": {"M3": 0.9, "M4": -0.9},
    }
    w = {"i1": 2.0, "i2": 1.0, "i3": 2.0, "i4": 1.0}
    obs_z, offsets, cov = within_dim_equate(
        ["i1", "i2", "i3", "i4"], sat_z, w, ["M1", "M2", "M3", "M4", "M_empty"]
    )
    assert "M_empty" not in obs_z
    assert cov["M_empty"] == 0.0
    assert all(math.isfinite(v) for v in obs_z.values())
    assert all(math.isfinite(v) for v in offsets.values())

    # Single observed model & invalid kappa guard
    dz, dse, k_val = empirical_bayes_shrink(
        ["i1"], {"i1": {"M1": 0.5}}, {"i1": 0.0}, {"M1": 0.5}, {"M1": 1.0}, {"i1": 1.0}, ["M1"]
    )
    assert dz == {"M1": 0.0}
    assert dse == {"M1": 0.0}
    assert 0.05 <= k_val <= 0.35

    with pytest.raises(ValueError):
        empirical_bayes_shrink(
            ["i1"],
            {"i1": {"M1": 0.5}},
            {"i1": 0.0},
            {"M1": 0.5},
            {"M1": 1.0},
            {"i1": 1.0},
            ["M1"],
            kappa="invalid_mode",
        )
