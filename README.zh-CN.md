# AI 模型能力排行榜与统计评估框架

[English](README.md) | [繁體中文](README.zh-TW.md) | **简体中文**

[![CI](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Zero Runtime Deps](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)

**线上互动排行榜：** https://solis925.github.io/ai-model-leaderboard/

多维度 AI 模型能力统计评估引擎与零后端互动式网页排行榜。本仓库结合开源统计评分核心库（`src/rank_eval/`）与纯静态前端展示，支持八维实时权重调参、Cost-Pareto 效率前沿分析，以及单期静态稳健性检定。

> **数据隔离声明：** 本仓库刻意移除所有私有细项基准映射、内部权重向量及历史快照记录。`examples/` 目录提供完全自足的合成测试数据，可供确定性重现与验证整套评估流程的每一个阶段。

---

## 架构总览

```mermaid
flowchart LR
    A["原始评估记录<br/>（异构量尺与状态标签）"] --> B["sanitize.py<br/>隐藏 / 预览 / 存疑 / 临时标签过滤"]
    B --> C["normalize.py<br/>全池 Z-Score 标准化"]
    C --> D["impute.py<br/>两阶段自适应混合缺失拟合"]
    D --> E["consistency.py<br/>1/r 前段加权秩一致度引擎"]
    D --> F["robustness.py<br/>Spearman ρ 与 ±0.5σ 扰动区间"]
    G["标准化成本指标"] --> H["pareto.py<br/>相对成本缩放与 Pareto 前沿提取"]
    E & F & H --> I["pipeline.py -> 静态站点与一致性验证"]
```

---

## 核心工程亮点

| 工程挑战 | 实现方案 | 核心模块 |
|---|---|---|
| **污染数据过滤** | 拦截静默隐藏模型、`preview`/`gray` 分支及 `doubtful` 标记，并优先保留非 `provisional` 成熟版本 | [`sanitize.py`](src/rank_eval/sanitize.py) |
| **异构量尺与拟合泄漏** | 跨模型池 Z-Score 与 Logistic `(1, 100)` 压缩；两阶段自适应混合缺失拟合（`w=1.0` / `0.2` / `global`）前严格冻结只读快照 | [`normalize.py`](src/rank_eval/normalize.py), [`impute.py`](src/rank_eval/impute.py) |
| **前段排名与高缺失平衡** | 无参数 `1/r` 秩一致度优先对齐头部模型差异，并依样本覆盖动态重编为连续 `1..K` 整数权重 | [`consistency.py`](src/rank_eval/consistency.py) |
| **性价比权衡分析** | 相对成本比例缩放（`1.0x = 基准`）与非支配 Pareto 效率前沿提取 | [`pareto.py`](src/rank_eval/pareto.py) |
| **单期榜单稳健性验证** | 计算与全维度等权排序之 Spearman `ρ`（含同分处理），并输出 `±0.5σ` 缺失扰动分数区间与粗粒度置信等级（`H`/`M`/`L`） | [`robustness.py`](src/rank_eval/robustness.py) |

数学推导与算法细节请参阅 [METHODOLOGY.md](METHODOLOGY.md)。

---

## 快速开始

```bash
# 安装可编辑套件与测试依赖
pip install -e ".[dev]"

# 执行完整 Pytest 回归测试套件
pytest -v

# 执行端到端合成数据示范流程
python examples/run_demo.py
```

---

## 线上互动功能（`gh-pages`）

- **八维能力分布**：支持浏览器端滑杆实时调权与一键等权重排
- **静态稳健性指标**：实时计算当前权重与等权排序的 Spearman `ρ`，并显示各模型置信等级与分数浮动区间
- **性价比效率前沿（Cost-Pareto）**：默认聚焦前沿与优选节点，可依加权总分或单一维度（`D1`–`D8`）切换检视
- **多模型雷达叠加与全池平均基准线**：支持展开列及比较区选用浅灰全池平均基准对照、厂商分组统计、深浅主题切换与繁／简／英三语界面

---

## 免责声明

本榜单为个人整理之非官方参考资料，并非任何机构之认证或背书，亦与任何模型开发商无关。模型表现会随版本、设置与任务类型大幅变动，所有商标与模型名称归其各自所有者所有。
