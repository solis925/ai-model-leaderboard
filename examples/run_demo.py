"""Run the complete open-source pipeline on synthetic benchmark data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rank_eval import run_evaluation


def main() -> None:
    payload = json.loads((ROOT / "examples" / "synthetic_raw.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))
    out = run_evaluation(payload, cfg)
    print(f"Models: {out['n_models']} | Items: {out['n_items']} | Dropped: {out['dropped_records']}")
    print(f"Spearman vs Equal Weights: {out['spearman_vs_equal']}")
    for row in out["leaderboard"]:
        p = " ★Pareto" if row.get("pareto_frontier") else ""
        print(
            f"  #{row['rank']} {row['model']:<14} score={row['score']:5.2f} "
            f"conf={row['confidence']} band={row['score_band']} cost={row.get('cost_index')}x{p}"
        )


if __name__ == "__main__":
    main()
