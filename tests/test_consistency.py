"""Tests for 1/r non-parametric rank-consistency engine."""

import pytest

from rank_eval.consistency import (
    assign_rank_weights,
    minranks_desc,
    reorder_weights_by_coverage,
    top_weighted_rank_consistency,
)


def test_identity_and_min_common_guard():
    anchor = {"M1": 95.0, "M2": 88.0, "M3": 76.0, "M4": 64.0, "M5": 50.0}
    assert top_weighted_rank_consistency(anchor, anchor) == pytest.approx(1.0)
    assert top_weighted_rank_consistency(anchor, {"M1": 90.0, "M2": 80.0}, min_common=4) is None


def test_top_rank_swap_penalized_more_than_bottom_swap():
    anchor = {"M1": 95.0, "M2": 90.0, "M3": 80.0, "M4": 70.0, "M5": 60.0, "M6": 50.0}
    swap_top = {"M1": 90.0, "M2": 95.0, "M3": 80.0, "M4": 70.0, "M5": 60.0, "M6": 50.0}
    swap_bot = {"M1": 95.0, "M2": 90.0, "M3": 80.0, "M4": 70.0, "M5": 50.0, "M6": 60.0}

    c_top = top_weighted_rank_consistency(anchor, swap_top)
    c_bot = top_weighted_rank_consistency(anchor, swap_bot)
    assert c_top is not None and c_bot is not None
    assert c_top < c_bot


def test_assign_rank_weights_orders_monotonically():
    items = {
        "anchor": {"M1": 95.0, "M2": 85.0, "M3": 75.0, "M4": 65.0},
        "aligned": {"M1": 90.0, "M2": 80.0, "M3": 70.0, "M4": 60.0},
        "inverted": {"M1": 60.0, "M2": 70.0, "M3": 80.0, "M4": 90.0},
    }
    w = assign_rank_weights("anchor", items, ["anchor", "aligned", "inverted"])
    assert w["anchor"] >= w["aligned"] > w["inverted"]
    assert sorted(w.values()) == [1, 2, 3]


def test_coverage_reordering_preserves_contiguous_integers_on_add_remove():
    base_w = {"full_item": 2.0, "sparse_item": 3.0, "mid_item": 1.0}
    obs = {
        "full_item": {"M1": 1.0, "M2": 0.5, "M3": 0.0, "M4": -0.5, "M5": -1.0, "M6": 0.2},
        "sparse_item": {"M1": 1.0, "M2": 0.0},
        "mid_item": {"M1": 1.0, "M2": 0.5, "M3": 0.0, "M4": -0.5, "M5": -1.0},
    }
    w1 = reorder_weights_by_coverage(["full_item", "sparse_item", "mid_item"], base_w, obs, 6)
    assert sorted(w1.values()) == [1, 2, 3]
    assert w1["full_item"] == 3
    assert w1["sparse_item"] == 2
    assert w1["mid_item"] == 1

    # Removing an item keeps contiguous 1..K integers without gaps
    w2 = reorder_weights_by_coverage(["full_item", "mid_item"], base_w, obs, 6)
    assert sorted(w2.values()) == [1, 2]
    assert w2["full_item"] == 2


def test_minranks_ties_nan_and_empty_inputs():
    ranks = minranks_desc({"A": 90.0, "B": 90.0, "C": 70.0, "Bad": float("nan")})
    assert ranks == {"A": 1.0, "B": 1.0, "C": 3.0}
    assert minranks_desc({}) == {}

    # Duplicate pool entries and non-finite scores are handled deterministically
    a = {"M1": 90.0, "M2": 80.0, "M3": 70.0, "M4": 60.0, "Bad": float("nan")}
    b = {"M1": 90.0, "M2": 80.0, "M3": 70.0, "M4": 60.0, "Bad": 10.0}
    assert top_weighted_rank_consistency(
        a, b, pool=["M1", "M1", "M2", "M3", "M4"]
    ) == pytest.approx(1.0)
    assert assign_rank_weights("anchor", {}, []) == {}
    assert reorder_weights_by_coverage([], {}, {}, 0) == {}
