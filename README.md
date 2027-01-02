# AI Model Capability Leaderboard & Evaluation Framework

**English** | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

[![CI](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml/badge.svg)](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Zero Runtime Deps](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)

**Live Interactive Leaderboard:** https://solis925.github.io/ai-model-leaderboard/

A multi-dimension AI capability evaluation engine and zero-backend interactive web leaderboard. This repository pairs the open-sourced statistical evaluation library (`src/rank_eval/`) with a static interactive frontend showcasing capability rankings across 32 models and 8 dimensions, real-time custom weight tuning, multi-source Cost-Pareto efficiency frontier analysis, and finite-population uncertainty checks.

> **Disclosure on Data Separation:** Proprietary raw benchmark item mappings, internal weighting vectors, and private snapshot histories are intentionally omitted from this repository. The `examples/` directory provides self-contained synthetic data to reproduce and test every pipeline stage deterministically.

---

## Architecture Overview

![Rank-Consistency Eval Architecture](docs/pipeline_overview.svg)

---

## Key Engineering Highlights

| Challenge | Solution Implemented | Module |
|---|---|---|
| **Polluted Feeds & Tier Mismatch** | Rejects hidden IDs, `preview`/`gray` branches, and `doubtful` slices; unifies all sources at peak non-provisional tier (`max > xhigh > persistent > high > medium > low`) | [`sanitize.py`](src/rank_eval/sanitize.py) |
| **Extreme Outliers & Scale Compression** | Subset Z-score + strictly monotonic `2.5*tanh(z/2.5)` item saturation; dynamically calibrated symmetric `[10, 95]` smooth T-score (`mid=52.5`, linear inside `q90(|z|)`) | [`normalize.py`](src/rank_eval/normalize.py) |
| **Missing Items Without Cross-Dim Leakage** | Zero cross-dimension regression or imputation: estimates item difficulty offsets purely within each dimension and applies dynamic Empirical Bayes shrinkage (`κ_k in [0.05, 0.35]`) | [`equate.py`](src/rank_eval/equate.py) |
| **Anchor-Aligned Integer Weighting** | Top-weighted rank consistency with competition tie-breaking (`minranks_desc`) assigns contiguous integer weights (`N..1`) per dimension | [`consistency.py`](src/rank_eval/consistency.py) |
| **Cost & Dual-Mode Speed Frontier** | Peak-tier filtering + two-way Huber-IRLS (`δ=0.5`) log equating (`log_equate_costs`, `log_equate_latency` centered at `1.00x`), dual-mode speed frontier (`extract_speed_frontier` for latency & `tok/s`), and Cost ∩ Speed `find_dual_frontier_sweetspots` | [`pareto.py`](src/rank_eval/pareto.py) |
| **Ranking Stability & Preset Matrix** | Tie-aware Spearman `ρ`, finite-population SE bands via `inv_smooth_t` (`H`/`M`/`L` tiers), and `evaluate_preset_sensitivity` scenario weight stability matrix | [`robustness.py`](src/rank_eval/robustness.py) |

See [METHODOLOGY.md](METHODOLOGY.md) for mathematical formulations.

---

## Quickstart & CLI

```bash
pip install -e ".[dev]"
pytest -v
python examples/run_demo.py

# Official CLI (JSON / Markdown / CSV, stdlib only)
rank-eval --data examples/synthetic_raw.json --config config.example.json --format markdown --top 5
python -m rank_eval.pipeline --data examples/synthetic_raw.json --config config.example.json --format csv --output leaderboard.csv
```

### Dual-Mode Speed Frontier, Sweetspots & Preset Sensitivity API

```python
from rank_eval import (
    evaluate_preset_sensitivity,
    extract_speed_frontier,
    find_dual_frontier_sweetspots,
    log_equate_latency,
)

rel_lat, diag = log_equate_latency(latencies_by_source, return_diagnostics=True)
lat_frontier = extract_speed_frontier(models, scores, rel_lat, lower_is_better=True)
tps_frontier = extract_speed_frontier(models, scores, throughput, lower_is_better=False)
sweet = find_dual_frontier_sweetspots(models, scores, rel_costs, rel_lat)
sens = evaluate_preset_sensitivity(dim_scores, baseline_weights, presets, top_k=5)
```

---

## Live Web Features (`gh-pages`)

- **32 Models × 8 Dimensions (`10–95` Scale)** (`D1`–`D8`: Agentic, Coding, Expertise, Text, Design, Reasoning, Experience, Alignment) with instant browser-side slider weight re-ranking and one-click equal-weight comparison
- **Static Robustness & Low-Coverage Indicators**: live Spearman `ρ` against baseline/equal weights, per-model confidence tiers (`H`/`M`/`L`) and sampling uncertainty bands, plus muted text styling (plain gray, or muted green for a model's top dimension) when a dimension has fewer samples / lower coverage
- **Cost-Efficiency Pareto Frontier**: 7-source strict same-tier (peak effort) + Huber-IRLS (`δ=0.5`) log-equated relative cost multiple (`1.00x` pool median, **API usage-based pricing, not monthly subscriptions**); defaults to showing **all** models with complete label placement across weighted score and every dimension (`D1`–`D8`), with one-click toggle to focus on frontier/high-value nodes
- **Speed vs Intelligence Frontier**: Dual-mode scatter below the cost chart — **4-source equated task duration (`1.00x` median, 32/32 models, lower is faster, incl. reasoning length — default)** and **Output speed (`tok/s`, 31/32 models, higher is faster)** — synced to live weights across weighted score and `D1`–`D8` with frontier & focus toggle
- **Multi-Model & Pool-Average Radar Overlay**, vendor breakdowns, light/dark themes, and EN / 繁中 / 简中 localization

---

## Disclaimer

Unofficial, independently compiled reference. Not endorsed by or affiliated with any organization or model provider. Model performance varies with version, configuration, and task type. All trademarks and model names belong to their respective owners.
