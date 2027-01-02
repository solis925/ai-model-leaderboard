"""Tests for Z-score normalization and two-phase hybrid imputation."""

import math

from rank_eval.impute import adaptive_min_items, two_phase_hybrid_impute
from rank_eval.normalize import logistic_compress, normalize_items


def test_adaptive_thresholds():
    assert adaptive_min_items(4) == 2
    assert adaptive_min_items(5) == 2
    assert adaptive_min_items(6) == 3
    assert adaptive_min_items(8) == 3
    assert adaptive_min_items(9) == 4


def test_two_phase_imputation_order_invariance_and_isolation():
    models = ["M1", "M2", "M3", "M4"]
    # M4 misses item_b & item_c in D1; both must read only raw item_a without cross-leakage
    raw = {
        "item_a": {"M1": 90.0, "M2": 80.0, "M3": 70.0, "M4": 60.0},
        "item_b": {"M1": 92.0, "M2": 82.0, "M3": 72.0},
        "item_c": {"M1": 88.0, "M2": 78.0, "M3": 68.0},
        "item_d": {"M1": 70.0, "M2": 75.0, "M3": 60.0, "M4": 95.0},
    }
    norm = normalize_items(raw, models)
    item_to_dims = {
        "item_a": ["D1"],
        "item_b": ["D1"],
        "item_c": ["D1"],
        "item_d": ["D2"],
    }
    filled_fwd, _ = two_phase_hybrid_impute(norm, models, item_to_dims)
    norm_rev = {k: norm[k] for k in reversed(list(norm.keys()))}
    filled_rev, _ = two_phase_hybrid_impute(norm_rev, models, item_to_dims)

    for item in filled_fwd:
        for m in models:
            assert math.isfinite(filled_fwd[item][m])
            assert math.isclose(filled_fwd[item][m], filled_rev[item][m], rel_tol=1e-12)

    # M4 had only 1 observed item in D1 (< threshold 2), so it blends 0.2 * dim + 0.8 * global
    assert math.isclose(filled_fwd["item_b"]["M4"], filled_fwd["item_c"]["M4"], rel_tol=1e-12)


def test_logistic_compression_bounds_and_monotonicity():
    vals = [logistic_compress(x, 0.0, 1.0) for x in (-100.0, -2.0, 0.0, 2.0, 100.0)]
    assert all(1.0 <= v <= 100.0 and math.isfinite(v) for v in vals)
    assert vals == sorted(vals)
    assert math.isnan(logistic_compress(float("nan")))
    assert math.isfinite(logistic_compress(0.5, 0.0, 0.0))


def test_two_phase_impute_empty_and_nan_isolation():
    filled, audit = two_phase_hybrid_impute({}, ["M1"], {})
    assert filled == {} and audit == []

    mat = {"i1": {"M1": 1.0, "M2": float("nan")}, "i2": {"M1": 0.5}}
    filled2, _ = two_phase_hybrid_impute(mat, ["M1", "M2"], {"i1": ["D1"], "i2": ["D1"]})
    assert all(math.isfinite(v) for row in filled2.values() for v in row.values())
