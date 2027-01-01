# AI Model Capability Leaderboard & Evaluation Framework

**English** | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

[![CI](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Zero Runtime Deps](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)

**Live Interactive Leaderboard:** https://solis925.github.io/ai-model-leaderboard/

A multi-dimension AI capability evaluation engine and zero-backend interactive web leaderboard. This repository pairs the open-sourced statistical evaluation library (`src/rank_eval/`) with a static interactive frontend showcasing capability rankings across 32 models and 8 dimensions, real-time custom weight tuning, multi-source Cost-Pareto efficiency frontier analysis, and finite-population uncertainty checks.

> **Disclosure on Data Separation:** Proprietary raw benchmark item mappings, internal weighting vectors, and private snapshot histories are intentionally omitted from this repository. The `examples/` directory provides self-contained synthetic data to reproduce and test every pipeline stage deterministically.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Raw Evaluation Records<br/>(Heterogeneous Scales & Tiers)"] --> B["sanitize.py<br/>Hidden / Preview / Doubtful / Peak-Tier Filter"]
    B --> C["normalize.py<br/>Pool Z-Score & 2.5*tanh Saturation"]
    C --> D["equate.py<br/>Within-Dim Equating & Empirical Bayes Shrinkage"]
    D --> E["normalize.py<br/>Symmetric Dynamic [10, 95] Smooth T-Score"]
    D --> F["robustness.py<br/>Spearman ρ & Sampling SE Uncertainty Bands"]
    G["Multi-Source Cost Metrics"] --> H["pareto.py<br/>Huber-IRLS Log Equating & Pareto Frontier"]
    E & F & H --> I["pipeline.py -> Static Site & Verification"]
```

---

## Key Engineering Highlights

| Challenge | Solution Implemented | Module |
|---|---|---|
| **Polluted Feeds & Tier Mismatch** | Rejects hidden IDs, `preview`/`gray` branches, and `doubtful` slices; unifies all sources at peak non-provisional tier (`max > xhigh > persistent > high > medium > low`) | [`sanitize.py`](src/rank_eval/sanitize.py) |
| **Extreme Outliers & Scale Compression** | Subset Z-score + strictly monotonic `2.5*tanh(z/2.5)` item saturation; dynamically calibrated symmetric `[10, 95]` smooth T-score (`mid=52.5`, linear inside `q90(|z|)`) | [`normalize.py`](src/rank_eval/normalize.py) |
| **Missing Items Without Cross-Dim Leakage** | Zero cross-dimension regression or imputation: estimates item difficulty offsets purely within each dimension and applies dynamic Empirical Bayes shrinkage (`κ_k in [0.05, 0.35]`) | [`equate.py`](src/rank_eval/equate.py) |
| **Anchor-Aligned Integer Weighting** | Top-weighted rank consistency with competition tie-breaking (`minranks_desc`) assigns contiguous integer weights (`N..1`) per dimension | [`consistency.py`](src/rank_eval/consistency.py) |
| **Multi-Source Cost Comparability** | Strict same-tier (peak effort) filtering per source (`max > xhigh > persistent > high > medium > low > default`) before two-way Huber-IRLS (`δ=0.5`) additive equating in log-cost space centered at `1.00x` pool median (robust to single-source outliers) + `O(N log N)` Pareto frontier | [`pareto.py`](src/rank_eval/pareto.py) |
| **Ranking Stability & Sampling Bands** | Tie-aware Spearman `ρ` vs equal-weight baseline & finite-population dimension SE propagated through `inv_smooth_t` with coarse confidence tiers (`H`/`M`/`L`) | [`robustness.py`](src/rank_eval/robustness.py) |

See [METHODOLOGY.md](METHODOLOGY.md) for mathematical formulations.

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
python examples/run_demo.py
```

---

## Live Web Features (`gh-pages`)

- **32 Models × 8 Dimensions (`10–95` Scale)** with instant browser-side slider weight re-ranking and one-click equal-weight comparison
- **Static Robustness & Low-Coverage Indicators**: live Spearman `ρ` against baseline/equal weights, per-model confidence tiers (`H`/`M`/`L`) and sampling uncertainty bands, plus muted text styling (plain gray, or muted green for a model's top dimension) when a dimension has fewer samples / lower coverage
- **Cost-Efficiency Pareto Frontier**: 7-source strict same-tier (peak effort) + Huber-IRLS (`δ=0.5`) log-equated relative cost multiple (`1.00x` pool median); defaults to showing **all** models with complete label placement across weighted score and every dimension (`D1`–`D8`), with one-click toggle to focus on frontier/high-value nodes
- **Speed vs Intelligence Frontier**: Dual-mode scatter below the cost chart — **Task duration (`1.00x` median, 32/32 models, lower is faster, incl. reasoning length — default)** and **Output speed (`tok/s`, 31/32 models, higher is faster)** — synced to live weights across weighted score and `D1`–`D8` with frontier & focus toggle
- **Multi-Model & Pool-Average Radar Overlay**, vendor breakdowns, light/dark themes, and EN / 繁中 / 简中 localization

---

## Disclaimer

Unofficial, independently compiled reference. Not endorsed by or affiliated with any organization or model provider. Model performance varies with version, configuration, and task type. All trademarks and model names belong to their respective owners.
