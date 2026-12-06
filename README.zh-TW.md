# AI 模型能力排行榜與統計評估框架

[English](README.md) | **繁體中文** | [简体中文](README.zh-CN.md)

[![CI](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Zero Runtime Deps](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)

**線上互動排行榜：** https://solis925.github.io/ai-model-leaderboard/

多維度 AI 模型能力統計評估引擎與零後端互動式網頁排行榜。本倉庫結合開源統計評分核心庫（`src/rank_eval/`）與純靜態前端展示，支援八維即時權重調參、Cost-Pareto 效率前沿分析，以及單期靜態穩健性檢定。

> **資料隔離聲明：** 本倉庫刻意移除所有私有細項基準映射、內部權重向量及歷史快照紀錄。`examples/` 目錄提供完全自足的合成測試資料，可供確定性重現與驗證整套評估流程的每一個階段。

---

## 架構總覽

```mermaid
flowchart LR
    A["原始評估紀錄<br/>（異構量尺與狀態標籤）"] --> B["sanitize.py<br/>隱藏 / 預覽 / 存疑 / 臨時標籤過濾"]
    B --> C["normalize.py<br/>全池 Z-Score 標準化"]
    C --> D["impute.py<br/>兩階段自適應混合缺失擬合"]
    D --> E["consistency.py<br/>1/r 前段加權秩一致度引擎"]
    D --> F["robustness.py<br/>Spearman ρ 與 ±0.5σ 擾動區間"]
    G["標準化成本指標"] --> H["pareto.py<br/>相對成本縮放與 Pareto 前沿提取"]
    E & F & H --> I["pipeline.py -> 靜態站點與一致性驗證"]
```

---

## 核心工程亮點

| 工程挑戰 | 實作解法 | 核心模組 |
|---|---|---|
| **污染數據過濾** | 攔截靜默隱藏模型、`preview`/`gray` 分支及 `doubtful` 標記，並優先保留非 `provisional` 成熟版本 | [`sanitize.py`](src/rank_eval/sanitize.py) |
| **異構量尺與擬合洩漏** | 跨模型池 Z-Score 與 Logistic `(1, 100)` 壓縮；兩階段自適應混合缺失擬合（`w=1.0` / `0.2` / `global`）前嚴格凍結唯讀快照 | [`normalize.py`](src/rank_eval/normalize.py), [`impute.py`](src/rank_eval/impute.py) |
| **前段排名與高缺失平衡** | 無參數 `1/r` 秩一致度優先對齊頭部模型差異，並依樣本覆蓋動態重編為連續 `1..K` 整數權重 | [`consistency.py`](src/rank_eval/consistency.py) |
| **性價比權衡分析** | 相對成本比例縮放（`1.0x = 基準`）與非支配 Pareto 效率前沿提取 | [`pareto.py`](src/rank_eval/pareto.py) |
| **單期榜單穩健性驗證** | 計算與全維度等權排序之 Spearman `ρ`（含同分處理），並輸出 `±0.5σ` 缺失擾動分數區間與粗粒度置信等級（`H`/`M`/`L`） | [`robustness.py`](src/rank_eval/robustness.py) |

數學推導與演算法細節請參閱 [METHODOLOGY.md](METHODOLOGY.md)。

---

## 快速開始

```bash
# 安裝可編輯套件與測試依賴
pip install -e ".[dev]"

# 執行完整 Pytest 回歸測試套件
pytest -v

# 執行端對端合成資料示範流程
python examples/run_demo.py
```

---

## 線上互動功能（`gh-pages`）

- **八維能力分佈**：支援瀏覽器端滑桿即時調權與一鍵等權重排
- **靜態穩健性指標**：即時計算目前權重與等權排序的 Spearman `ρ`，並顯示各模型置信等級與分數浮動區間
- **性價比效率前沿（Cost-Pareto）**：預設聚焦前沿與優選節點，可依加權總分或單一維度（`D1`–`D8`）切換檢視
- **多模型雷達疊加與全池平均基準線**：支援展開列及比較區選用淺灰全池平均基準對照、廠商分組統計、深淺主題切換與繁／簡／英三語介面

---

## 免責聲明

本榜單為個人整理之非官方參考資料，並非任何機構之認證或背書，亦與任何模型開發商無關。模型表現會隨版本、設定與任務類型大幅變動，所有商標與模型名稱歸其各自擁有者所有。
