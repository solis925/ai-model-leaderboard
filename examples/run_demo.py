"""Run the complete open-source pipeline on synthetic benchmark data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from rank_eval import (
        evaluate_preset_sensitivity,
        extract_speed_frontier,
        find_dual_frontier_sweetspots,
        log_equate_latency,
        run_evaluation,
    )

    payload = json.loads((ROOT / "examples" / "synthetic_raw.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))
    out = run_evaluation(payload, cfg)
    print(
        f"Models: {out['n_models']} | Items: {out['n_items']} | Dropped: {out['dropped_records']}"
    )
    print(f"Spearman vs Equal Weights: {out['spearman_vs_equal']}")
    for row in out["leaderboard"]:
        tags: list[str] = []
        if row.get("dual_frontier"):
            tags.append("★Dual")
        else:
            if row.get("pareto_frontier"):
                tags.append("★Cost")
            if row.get("speed_frontier"):
                tags.append("★Speed")
        if row.get("throughput_frontier"):
            tags.append("⚡Tok/s")
        tag_str = (" " + " ".join(tags)) if tags else ""
        score_str = f"{row['score']:5.2f}" if row["score"] is not None else "  N/A"
        print(
            f"  #{row['rank']} {row['model']:<14} score={score_str} "
            f"conf={row['confidence']} band={row['score_band']} "
            f"cost={row.get('cost_index')}x lat={row.get('latency_index')}x "
            f"tp={row.get('throughput')}tok/s{tag_str}"
        )

    models = [r["model"] for r in out["leaderboard"]]
    scores = {r["model"]: r["score"] for r in out["leaderboard"] if r["score"] is not None}
    costs = {r["model"]: r["cost_index"] for r in out["leaderboard"] if "cost_index" in r}
    lat_idx, lat_diag = log_equate_latency(
        payload["latencies_by_source"], return_diagnostics=True
    )
    tp_frontier = extract_speed_frontier(
        models, scores, payload["throughput"], lower_is_better=False
    )
    dual = find_dual_frontier_sweetspots(models, scores, costs, lat_idx)

    print("\n--- Dual-Mode Speed & Cost-Speed Sweetspots ---")
    print(f"Latency equating converged: {lat_diag['converged']} ({lat_diag['iterations']} iters)")
    print(f"Cost frontier           : {dual['cost_frontier']}")
    print(f"Speed frontier (latency): {dual['speed_frontier']}")
    print(f"Speed frontier (tok/s)  : {tp_frontier}")
    print(f"Dual-frontier models    : {dual['dual_frontier']}")
    print(f"Median sweetspots       : {dual['median_sweetspots']}")
    print(f"Gold sweetspots         : {dual['gold_sweetspots']}")

    dim_scores = {r["model"]: r["dimensions"] for r in out["leaderboard"]}
    presets = {
        "Equal_Weights": {"D1_Agentic": 1.0, "D2_Coding": 1.0, "D3_Reasoning": 1.0},
        "Agentic_Heavy": {"D1_Agentic": 5.0, "D2_Coding": 2.0, "D3_Reasoning": 1.0},
        "Coding_Heavy": {"D1_Agentic": 1.0, "D2_Coding": 5.0, "D3_Reasoning": 1.0},
        "Reasoning_Heavy": {"D1_Agentic": 1.0, "D2_Coding": 1.0, "D3_Reasoning": 5.0},
    }
    sens = evaluate_preset_sensitivity(dim_scores, cfg["dim_weights"], presets, top_k=3)
    print("\n--- Scenario Preset Sensitivity ---")
    for name, rho in sens["spearman_vs_baseline"].items():
        ov = sens["topk_overlap_vs_baseline"][name]
        print(f"  {name:<16} rho={rho} | top3_overlap={ov}/3 | #1={sens['top1_model'][name]}")
    print(f"Summary: {sens['summary']}")


if __name__ == "__main__":
    main()
