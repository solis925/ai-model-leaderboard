# AI 模型能力排行榜与统计评估框架

[English](README.md) | [繁體中文](README.zh-TW.md) | **简体中文**

[![CI](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Zero Runtime Deps](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)

**线上互动排行榜：** https://solis925.github.io/ai-model-leaderboard/

多维度 AI 模型能力统计评估引擎与零后端互动式网页排行榜。本仓库结合开源统计评分核心库（`src/rank_eval/`）与纯静态前端展示，支持 **32 个模型 × 8 维度**实时权重调参、多源对数等化 Cost-Pareto 效率前沿分析，以及有限样本稳健性检定。

> **数据隔离声明：** 本仓库刻意移除所有私有细项基准映射、内部权重向量及历史快照记录。`examples/` 目录提供完全自足的合成测试数据，可供确定性重现与验证整套评估流程的每一个阶段。

---

## 架构总览

```mermaid
flowchart LR
    A["原始评估记录<br/>（异构量尺与档位）"] --> B["sanitize.py<br/>隐藏 / 预览 / 存疑 / 峰值档位过滤"]
    B --> C["normalize.py<br/>子集 Z-Score 与 2.5·tanh 平滑饱和"]
    C --> D["equate.py<br/>同维双向等化与分维经验贝叶斯收缩"]
    D --> E["normalize.py<br/>对称动态 [10, 95] 平滑 T 分"]
    D --> F["robustness.py<br/>Spearman ρ 与抽样标准误置信带"]
    G["多源任务成本指标"] --> H["pareto.py<br/>对数双向等化与 Pareto 效率前沿"]
    E & F & H --> I["pipeline.py -> 静态站点与一致性验证"]
```

---

## 核心工程亮点

| 工程挑战 | 实现方案 | 核心模块 |
|---|---|---|
| **污染数据与档位错配** | 拦截隐藏 ID、`preview`/`gray` 分支及 `doubtful` 标记，全源统一采成熟非预览最高峰值档位（`max > xhigh > persistent > high > medium > low`） | [`sanitize.py`](src/rank_eval/sanitize.py) |
| **极端离群值与刻度挤压** | 子集 Z-Score ＋ 严格单调 `2.5·tanh(z/2.5)` 平滑饱和；依全表 `q90(|z|)` 动态校准对称 `[10, 95]` 平滑 T 分（中心 `52.5`） | [`normalize.py`](src/rank_eval/normalize.py) |
| **零跨维借分处理缺项** | 不做任何跨维回归与假值填补：纯以同维共同模型双向等化细项基准偏移，并依维度信噪比动态套用经验贝叶斯收缩（`κ_k ∈ [0.05, 0.35]`） | [`equate.py`](src/rank_eval/equate.py) |
| **细项顺序定权** | 依前段秩一致度搭配并列取最高名次（`minranks_desc`），在维度内产生连续 `N..1` 整数权重 | [`consistency.py`](src/rank_eval/consistency.py) |
| **多源成本可比性** | 各源先做严格同档位（峰值推理档）过滤（`max > xhigh > persistent > high > medium > low > default`），再以对数域双向 Huber-IRLS（`δ=0.5`）加法等化消除缺榜偏移并自动降权单源离群值（全池中位数 = `1.00x`）与 `O(N log N)` 非支配 Pareto 前沿提取 | [`pareto.py`](src/rank_eval/pareto.py) |
| **稳定度与抽样区间** | 计算与等权排序之 Spearman `ρ`（含同分处理），并将有限样本维度标准误 `dim_se` 经 `inv_smooth_t` 传导为置信区间与 `H`/`M`/`L` 等级 | [`robustness.py`](src/rank_eval/robustness.py) |

数学推导与算法细节请参阅 [METHODOLOGY.md](METHODOLOGY.md)。

---

## 快速开始

```bash
pip install -e ".[dev]"
pytest -v
python examples/run_demo.py
```

---

## 线上互动功能（`gh-pages`）

- **32 模型 × 八维能力分布（`10–95` 刻度）**：支持浏览器端滑杆实时调权与一键等权重排
- **静态稳健性与低覆盖标示**：实时计算当前权重与等权／预设排序的 Spearman `ρ`、置信等级与分数浮动区间；当某维度样本较少／覆盖率偏低时以浅色数字提示（一般为浅灰，最强维度保留绿底配浅绿字）
- **性价比效率前沿（Cost-Pareto）**：采 7 源严格同档位（峰值档位）＋对数域 Huber-IRLS（`δ=0.5`）等化相对成本倍数（`1.00x` 中位数），默认显示**全部**模型并确保加权总分与各维度（`D1`–`D8`）标签完整显示，亦可一键切换聚焦前沿与优选节点
- **速度 vs 智能前沿**：位于成本图正下方，支持双模式切换——**单题耗时（`1.00x` 中位数，32/32 模型，越左越快，含推理长度；默认）**与**输出速度（`tok/s`，31/32 模型，越右越快）**，实时随权重与 `D1`–`D8` 联动并提供聚焦前沿切换
- **多模型雷达叠加与全池平均基准线**：支持展开列及比较区选用浅灰全池平均基准对照、厂商分组统计、深浅主题切换与繁／简／英三语界面

---

## 免责声明

本榜单为个人整理之非官方参考资料，并非任何机构之认证或背书，亦与任何模型开发商无关。模型表现会随版本、设置与任务类型大幅变动，所有商标与模型名称归其各自所有者所有。
