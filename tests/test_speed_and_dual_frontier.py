"""Unit tests for log latency equating, dual-mode speed frontier, and dual sweetspots."""

import math

import pytest

from rank_eval import (
    extract_speed_frontier,
    find_dual_frontier_sweetspots,
    log_equate_latency,
)


def test_log_equate_latency_median_and_outlier_robustness():
    by_source = {
        "lat_a": {"M1": 20.0, "M2": 10.0, "M3": 5.0},
        "lat_b": {"M1": 40.0, "M2": 20.0, "M3": 10.0},
        "lat_c": {"M1": 60.0, "M2": 30.0, "M3": 15.0},
        # Single extreme outlier for M1 should be downweighted by Huber-IRLS
        "lat_outlier": {"M1": 400.0, "M2": 10.0, "M3": 5.0},
    }
    rel, diag = log_equate_latency(
        by_source, huber_delta=0.5, n_iter=40, return_diagnostics=True
    )
    assert diag["converged"] is True
    assert diag["n_sources"] == 4
    assert diag["n_models"] == 3
    assert set(diag["source_biases"].keys()) == set(by_source.keys())
    assert rel["M2"] == pytest.approx(1.0, rel=1e-2)
    assert rel["M3"] == pytest.approx(0.5, rel=0.05)
    assert 1.8 <= rel["M1"] < 3.0

    rel_only = log_equate_latency(by_source, huber_delta=0.5, n_iter=40)
    assert rel_only == rel


def test_log_equate_latency_edge_cases():
    assert log_equate_latency({}) == {}
    empty_rel, empty_diag = log_equate_latency({}, return_diagnostics=True)
    assert empty_rel == {}
    assert empty_diag["n_sources"] == 0
    assert empty_diag["converged"] is True

    bad_sources = {
        "s1": {
            "Neg": -2.0,
            "Zero": 0.0,
            "Nan": float("nan"),
            "Inf": float("inf"),
            "Bool": True,
            "Good": 12.5,
        }
    }
    rel = log_equate_latency(bad_sources)
    assert rel == {"Good": pytest.approx(1.0)}
    filtered = log_equate_latency({"s1": {"A": 2.0, "B": 4.0}}, candidates=["A"])
    assert list(filtered.keys()) == ["A"]


def test_extract_speed_frontier_latency_and_throughput_modes():
    models = ["FastLow", "Dominated", "Sweet", "FastReasoner", "Flagship"]
    scores = {
        "FastLow": 50.0,
        "Dominated": 48.0,
        "Sweet": 75.0,
        "FastReasoner": 72.0,
        "Flagship": 90.0,
    }
    latencies = {
        "FastLow": 0.3,
        "Dominated": 0.6,
        "Sweet": 0.8,
        "FastReasoner": 2.2,
        "Flagship": 1.6,
    }
    throughput = {
        "FastLow": 220.0,
        "Dominated": 140.0,
        "Sweet": 110.0,
        "FastReasoner": 155.0,
        "Flagship": 60.0,
    }

    lat_f = extract_speed_frontier(models, scores, latencies, lower_is_better=True)
    assert lat_f == ["FastLow", "Sweet", "Flagship"]

    tp_f = extract_speed_frontier(models, scores, throughput, lower_is_better=False)
    assert tp_f == ["FastLow", "FastReasoner", "Sweet", "Flagship"]

    # Positional sequence inputs must match dict inputs identically
    lat_f_seq = extract_speed_frontier(
        models,
        [scores[m] for m in models],
        [latencies[m] for m in models],
        lower_is_better=True,
    )
    assert lat_f_seq == lat_f


def test_extract_speed_frontier_edges_and_tie_breaks():
    assert extract_speed_frontier([], {}, {}) == []
    assert extract_speed_frontier(["Solo"], {"Solo": 70.0}, {"Solo": 1.2}) == ["Solo"]

    # Exact ties on both metric and score resolve deterministically by model name
    models = ["Beta", "Alpha", "ZeroLat", "NegLat", "NanScore", "InfLat", "BoolLat", "Alpha"]
    scores = {
        "Beta": 80.0,
        "Alpha": 80.0,
        "ZeroLat": 95.0,
        "NegLat": 99.0,
        "NanScore": math.nan,
        "InfLat": 92.0,
        "BoolLat": 99.0,
    }
    metrics = {
        "Beta": 1.0,
        "Alpha": 1.0,
        "ZeroLat": 0.0,
        "NegLat": -0.5,
        "NanScore": 0.5,
        "InfLat": math.inf,
        "BoolLat": True,
    }
    assert extract_speed_frontier(models, scores, metrics, lower_is_better=True) == ["Alpha"]
    assert extract_speed_frontier(models, scores, metrics, lower_is_better=False) == ["Alpha"]


def test_find_dual_frontier_sweetspots_all_tiers():
    models = ["TopFlagship", "SlowPricey", "GoldSweet", "CheapSlow", "MiniFast"]
    scores = {
        "TopFlagship": 90.0,
        "SlowPricey": 82.0,
        "GoldSweet": 80.0,
        "CheapSlow": 65.0,
        "MiniFast": 55.0,
    }
    costs = {
        "TopFlagship": 3.0,
        "SlowPricey": 2.2,
        "GoldSweet": 0.8,
        "CheapSlow": 0.6,
        "MiniFast": 0.2,
    }
    latencies = {
        "TopFlagship": 1.6,
        "SlowPricey": 2.5,
        "GoldSweet": 0.7,
        "CheapSlow": 1.8,
        "MiniFast": 0.3,
    }
    res = find_dual_frontier_sweetspots(models, scores, costs, latencies)
    assert res["n_evaluated"] == 5
    assert res["cost_frontier"] == [
        "MiniFast",
        "CheapSlow",
        "GoldSweet",
        "SlowPricey",
        "TopFlagship",
    ]
    assert res["speed_frontier"] == ["MiniFast", "GoldSweet", "TopFlagship"]
    assert res["dual_frontier"] == ["TopFlagship", "GoldSweet", "MiniFast"]
    assert res["median_sweetspots"] == ["GoldSweet"]
    assert res["gold_sweetspots"] == ["GoldSweet"]
    assert res["medians"] == {"score": 80.0, "cost": 0.8, "latency": 1.6}

    # Throughput mode (higher is better)
    tp = {
        "TopFlagship": 60.0,
        "SlowPricey": 50.0,
        "GoldSweet": 150.0,
        "CheapSlow": 90.0,
        "MiniFast": 210.0,
    }
    res_tp = find_dual_frontier_sweetspots(
        models, scores, costs, tp, lower_latency_is_better=False
    )
    assert "GoldSweet" in res_tp["gold_sweetspots"]


def test_find_dual_frontier_sweetspots_edge_cases():
    empty = find_dual_frontier_sweetspots([], {}, {}, {})
    assert empty["n_evaluated"] == 0
    assert empty["dual_frontier"] == []
    assert empty["gold_sweetspots"] == []
    assert empty["medians"] == {"score": None, "cost": None, "latency": None}

    solo = find_dual_frontier_sweetspots(["M1"], [75.0], [1.0], [0.9])
    assert solo["dual_frontier"] == ["M1"]
    assert solo["gold_sweetspots"] == ["M1"]
    assert solo["n_evaluated"] == 1

    # Partial missingness: M2 missing latency still participates in cost_frontier cleanly
    partial = find_dual_frontier_sweetspots(
        ["M1", "M2", "M3"],
        {"M1": 85.0, "M2": 75.0, "M3": None},
        {"M1": 2.0, "M2": 0.5, "M3": 0.1},
        {"M1": 1.2, "M2": None, "M3": -1.0},
    )
    assert partial["cost_frontier"] == ["M2", "M1"]
    assert partial["speed_frontier"] == ["M1"]
    assert partial["dual_frontier"] == ["M1"]
    assert partial["n_evaluated"] == 1
