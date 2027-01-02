"""End-to-end regression tests on synthetic dataset."""

import json
import math
from pathlib import Path

from rank_eval import run_evaluation

ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_synthetic_pipeline():
    payload = json.loads((ROOT / "examples" / "synthetic_raw.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))

    out = run_evaluation(payload, cfg)
    assert out["n_models"] == 6
    assert out["n_items"] == 7
    # Three contaminated entries in synthetic_raw.json: preview, hidden_id, doubtful
    assert out["dropped_records"] == 3
    assert out["spearman_vs_equal"] is not None
    assert -1.0 <= out["spearman_vs_equal"] <= 1.0
    assert out["scale_params"]["mid"] == 52.5
    assert out["scale_params"]["cap"] == 42.5

    rows = {r["model"]: r for r in out["leaderboard"]}
    assert all(10.0 <= r["score"] <= 95.0 and math.isfinite(r["score"]) for r in rows.values())
    # Vertex-Mini has lower coverage than Atlas-Pro -> strictly wider uncertainty band
    w_atlas = rows["Atlas-Pro"]["score_band"][1] - rows["Atlas-Pro"]["score_band"][0]
    w_vertex = rows["Vertex-Mini"]["score_band"][1] - rows["Vertex-Mini"]["score_band"][0]
    assert w_atlas == 0.0
    assert w_vertex > 0.0
    assert rows["Atlas-Pro"]["confidence"] == "H"
    assert rows["Vertex-Mini"]["confidence"] == "L"
    assert any(r.get("pareto_frontier") for r in rows.values())


def test_pipeline_edge_cases_empty_and_partial_dimensions():
    empty_out = run_evaluation({"records": []}, {"candidates": ["M1"], "dimensions": ["D1"]})
    assert empty_out["n_models"] == 1
    assert empty_out["n_items"] == 0
    assert empty_out["leaderboard"][0]["score"] is None
    assert empty_out["spearman_vs_equal"] is None

    # Model missing an entire dimension must divide equal_scores by observed dims, not all dims
    payload = {
        "records": [
            {"item": "i1", "model": "M1", "score": 90.0},
            {"item": "i1", "model": "M2", "score": 70.0},
            {"item": "i1", "model": "M3", "score": 50.0},
            {"item": "i2", "model": "M1", "score": 85.0},
            {"item": "i2", "model": "M2", "score": 65.0},
        ],
        "costs": {"M1": 2.0, "M2": 1.0, "M3": 0.5},
    }
    cfg = {
        "candidates": ["M1", "M2", "M3", "M3"],
        "dimensions": ["D1", "D2"],
        "dim_weights": {"D1": 1.0, "D2": 1.0},
        "item_to_dims": {"i1": ["D1"], "i2": ["D2"]},
    }
    out = run_evaluation(payload, cfg)
    assert out["n_models"] == 3
    assert out["spearman_vs_equal"] == 1.0
    rows = {r["model"]: r for r in out["leaderboard"]}
    assert rows["M3"]["score"] is not None
    assert 10.0 <= rows["M3"]["score"] <= 95.0
