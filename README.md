# AI Model Capability Leaderboard & Evaluation Framework

**English** | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

[![CI](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Zero Runtime Deps](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)

**Live Interactive Leaderboard:** https://solis925.github.io/ai-model-leaderboard/

A multi-dimension AI capability evaluation engine and zero-backend interactive web leaderboard. This repository pairs the open-sourced statistical evaluation library (`src/rank_eval/`) with a static interactive frontend showcasing capability rankings, real-time custom weight tuning, Cost-Pareto efficiency frontier analysis, and single-snapshot statistical robustness checks.

> **Disclosure on Data Separation:** Proprietary raw benchmark item mappings, internal weighting vectors, and private snapshot histories are intentionally omitted from this repository. The `examples/` directory provides self-contained synthetic data to reproduce and test every pipeline stage deterministically.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Raw Evaluation Records<br/>(Heterogeneous Scales & Tiers)"] --> B["sanitize.py<br/>Hidden / Preview / Doubtful / Provisional Filter"]
    B --> C["normalize.py<br/>Pool Z-Score Standardization"]
    C --> D["impute.py<br/>Two-Phase Adaptive Hybrid Imputation"]
    D --> E["consistency.py<br/>1/r Top-Weighted Rank Consistency"]
    D --> F["robustness.py<br/>Spearman ρ & ±0.5σ Sensitivity Bands"]
    G["Normalized Cost Metrics"] --> H["pareto.py<br/>Relative Cost Scaling & Pareto Frontier"]
    E & F & H --> I["pipeline.py -> Static Site & Verification"]
```

---

## Key Engineering Highlights

| Challenge | Solution Implemented | Module |
|---|---|---|
| **Polluted Feeds** | Intercepts silently hidden models, `preview`/`gray` branches, `doubtful` flags, and prefers mature non-`provisional` tiers | [`sanitize.py`](src/rank_eval/sanitize.py) |
| **Incompatible Scales & Imputation Leakage** | Cross-pool Z-score + Logistic `(1, 100)` compression; strict read-only snapshot freeze before two-phase adaptive imputation (`w=1.0` / `0.2` / `global`) | [`normalize.py`](src/rank_eval/normalize.py), [`impute.py`](src/rank_eval/impute.py) |
| **Top-Tier Ordering & Sparse Items** | Non-parametric `1/r` rank consistency objective prioritizing frontier agreement + dynamic coverage-aware `1..K` integer re-indexing | [`consistency.py`](src/rank_eval/consistency.py) |
| **Cost-Efficiency Tradeoffs** | Pool-relative cost scaling (`1.0x = reference`) and O(N log N) non-dominated Pareto frontier extraction | [`pareto.py`](src/rank_eval/pareto.py) |
| **Ranking Stability Verification** | Tie-aware Spearman `ρ` vs equal-weight baseline & `±0.5σ` missingness perturbation intervals with coarse confidence tiers (`H`/`M`/`L`) | [`robustness.py`](src/rank_eval/robustness.py) |

See [METHODOLOGY.md](METHODOLOGY.md) for mathematical formulations.

---

## Quickstart

```bash
# Install editable package with dev test runner
pip install -e ".[dev]"

# Run full pytest regression suite
pytest -v

# Execute end-to-end synthetic demo pipeline
python examples/run_demo.py
```

---

## Live Web Features (`gh-pages`)

- **Eight-Dimension Capability Profiling** with instant browser-side slider weight re-ranking
- **Static Robustness Indicators**: live Spearman `ρ` against equal weights plus per-model confidence tiers and uncertainty bands
- **Cost-Efficiency Pareto Frontier**: focused frontier/value view by default, switchable across weighted score and individual dimensions (`D1`–`D8`)
- **Multi-Model & Pool-Average Radar Overlay**, vendor breakdowns, light/dark themes, and EN / 繁中 / 简中 localization

---

## Disclaimer

Unofficial, independently compiled reference. Not endorsed by or affiliated with any organization or model provider. Model performance varies with version, configuration, and task type. All trademarks and model names belong to their respective owners.
