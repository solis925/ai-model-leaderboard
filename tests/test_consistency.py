"""Tests for 1/r non-parametric rank-consistency engine."""

import pytest

from rank_eval.consistency import assign_rank_weights, top_weighted_rank_consistency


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
