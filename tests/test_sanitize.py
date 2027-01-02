"""Tests for anti-contamination sanitization and provisional tier resolution."""

from rank_eval.sanitize import SanitizeConfig, filter_records, select_preferred_tier


def test_blocks_hidden_gray_doubtful_and_nan():
    cfg = SanitizeConfig(hidden_ids=frozenset({"internal-canary"}))
    records = [
        {"item": "i1", "model": "Model-A", "score": 82.0},
        {"item": "i1", "model": "Model-B", "model_id": "internal-canary", "score": 99.0},
        {"item": "i1", "model": "Model-C Preview", "score": 95.0},
        {"item": "i1", "model": "Model-D (灰度)", "score": 94.0},
        {"item": "i1", "model": "Model-E", "score": 91.0, "doubtful": True},
        {"item": "i1", "model": "Model-F", "score": float("nan")},
        {"item": "i1", "model": "Model-G", "score": True},
    ]

    kept, dropped = filter_records(records, cfg)
    assert [r["model"] for r in kept] == ["Model-A"]
    reasons = {d.model: d.reason for d in dropped}
    assert reasons["Model-B"] == "hidden_id"
    assert reasons["Model-C Preview"].startswith("blocked_marker:")
    assert reasons["Model-D (灰度)"].startswith("blocked_marker:")
    assert reasons["Model-E"] == "doubtful"
    assert reasons["Model-F"] == "invalid_score"
    assert reasons["Model-G"] == "invalid_score"


def test_prefers_non_provisional_and_higher_games():
    cfg = SanitizeConfig(prefer_non_provisional=True, tier_priority=("high", "max", "default"))
    records = [
        {
            "item": "ui",
            "model": "Alpha",
            "tier": "low",
            "score": 1500.0,
            "provisional": True,
            "games": 12,
        },
        {
            "item": "ui",
            "model": "Alpha",
            "tier": "max",
            "score": 1358.0,
            "provisional": False,
            "games": 113,
        },
        {
            "item": "ui",
            "model": "Beta",
            "tier": "high",
            "score": 1180.0,
            "provisional": False,
            "games": 80,
        },
        {
            "item": "ui",
            "model": "Beta",
            "tier": "high",
            "score": 1210.0,
            "provisional": False,
            "games": 420,
        },
    ]
    picked = select_preferred_tier(records, cfg)
    assert picked[("ui", "Alpha")] == 1358.0
    assert picked[("ui", "Beta")] == 1210.0


def test_none_keys_whitespace_normalization_and_bad_games():
    records = [
        {"item": None, "model": "Alpha", "score": 80.0},
        {"item": "i1", "model": None, "score": 80.0},
        {"item": "  i1 ", "model": " Alpha ", "score": 88.5, "tier": None, "games": "N/A"},
    ]
    kept, dropped = filter_records(records)
    assert len(dropped) == 2
    assert all(d.reason == "missing_key" for d in dropped)
    assert len(kept) == 1
    assert kept[0]["model"] == "Alpha"
    assert kept[0]["item"] == "i1"

    picked = select_preferred_tier(kept)
    assert picked[("i1", "Alpha")] == 88.5
