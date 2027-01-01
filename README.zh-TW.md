# AI 模型能力排行榜與統計評估框架

[English](README.md) | **繁體中文** | [简体中文](README.zh-CN.md)

[![CI](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/solis925/ai-model-leaderboard/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Zero Runtime Deps](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)

**線上互動排行榜：** https://solis925.github.io/ai-model-leaderboard/

多維度 AI 模型能力統計評估引擎與零後端互動式網頁排行榜。本倉庫結合開源統計評分核心庫（`src/rank_eval/`）與純靜態前端展示，支援 **32 個模型 × 8 維度**即時權重調參、多源對數等化 Cost-Pareto 效率前沿分析，以及有限樣本穩健性檢定。

> **資料隔離聲明：** 本倉庫刻意移除所有私有細項基準映射、內部權重向量及歷史快照紀錄。`examples/` 目錄提供完全自足的合成測試資料，可供確定性重現與驗證整套評估流程的每一個階段。

---

## 架構總覽

```mermaid
flowchart LR
    A["原始評估紀錄<br/>（異構量尺與檔位）"] --> B["sanitize.py<br/>隱藏 / 預覽 / 存疑 / 峰值檔位過濾"]
    B --> C["normalize.py<br/>子集 Z-Score 與 2.5·tanh 平滑飽合"]
    C --> D["equate.py<br/>同維雙向等化與分維經驗貝葉斯收縮"]
    D --> E["normalize.py<br/>對稱動態 [10, 95] 平滑 T 分"]
    D --> F["robustness.py<br/>Spearman ρ 與抽樣標準誤置信帶"]
    G["多源任務成本指標"] --> H["pareto.py<br/>對數雙向等化與 Pareto 效率前沿"]
    E & F & H --> I["pipeline.py -> 靜態站點與一致性驗證"]
```

---

## 核心工程亮點

| 工程挑戰 | 實作解法 | 核心模組 |
|---|---|---|
| **污染數據與檔位錯配** | 攔截隱藏 ID、`preview`/`gray` 分支及 `doubtful` 標記，全源統一採成熟非預覽最高峰值檔位（`max > xhigh > persistent > high > medium > low`） | [`sanitize.py`](src/rank_eval/sanitize.py) |
| **極端離群值與刻度擠壓** | 子集 Z-Score ＋ 嚴格單調 `2.5·tanh(z/2.5)` 平滑飽合；依全表 `q90(|z|)` 動態校準對稱 `[10, 95]` 平滑 T 分（中心 `52.5`） | [`normalize.py`](src/rank_eval/normalize.py) |
| **零跨維借分處理缺項** | 不做任何跨維回歸與假值填補：純以同維共同模型雙向等化細項基準偏移，並依維度信噪比動態套用經驗貝葉斯收縮（`κ_k ∈ [0.05, 0.35]`） | [`equate.py`](src/rank_eval/equate.py) |
| **細項順序定權** | 依前段秩一致度搭配並列取最高名次（`minranks_desc`），在維度內產生連續 `N..1` 整數權重 | [`consistency.py`](src/rank_eval/consistency.py) |
| **多源成本可比性** | 各源先做嚴格同檔位（峰值推理檔）過濾（`max > xhigh > persistent > high > medium > low > default`），再以對數域雙向 Huber-IRLS（`δ=0.5`）加法等化消除缺榜偏移並自動降權單源離群值（全池中位數 = `1.00x`）與 `O(N log N)` 非支配 Pareto 前沿提取 | [`pareto.py`](src/rank_eval/pareto.py) |
| **穩定度與抽樣區間** | 計算與等權排序之 Spearman `ρ`（含同分處理），並將有限樣本維度標準誤 `dim_se` 經 `inv_smooth_t` 傳導為置信區間與 `H`/`M`/`L` 等級 | [`robustness.py`](src/rank_eval/robustness.py) |

數學推導與演算法細節請參閱 [METHODOLOGY.md](METHODOLOGY.md)。

---

## 快速開始

```bash
pip install -e ".[dev]"
pytest -v
python examples/run_demo.py
```

---

## 線上互動功能（`gh-pages`）

- **32 模型 × 八維能力分佈（`10–95` 刻度）**：支援瀏覽器端滑桿即時調權與一鍵等權重排
- **靜態穩健性與低覆蓋標示**：即時計算目前權重與等權／預設排序的 Spearman `ρ`、置信等級與分數浮動區間；當某維度樣本較少／覆蓋率偏低時以淺色數字提示（一般為淺灰，最強維度保留綠底配淺綠字）
- **性價比效率前沿（Cost-Pareto）**：採 7 源嚴格同檔位（峰值檔位）＋對數域 Huber-IRLS（`δ=0.5`）等化相對成本倍數（`1.00x` 中位數），預設顯示**全部**模型並確保加權總分與各維度（`D1`–`D8`）標籤完整顯示，亦可一鍵切換聚焦前沿與優選節點
- **速度 vs 智能前沿**：位於成本圖正下方，支援雙模式切換——**單題耗時（`1.00x` 中位數，32/32 模型，越左越快，含推理長度；預設）**與**輸出速度（`tok/s`，31/32 模型，越右越快）**，即時隨權重與 `D1`–`D8` 連動並提供聚焦前沿切換
- **多模型雷達疊加與全池平均基準線**：支援展開列及比較區選用淺灰全池平均基準對照、廠商分組統計、深淺主題切換與繁／簡／英三語介面

---

## 免責聲明

本榜單為個人整理之非官方參考資料，並非任何機構之認證或背書，亦與任何模型開發商無關。模型表現會隨版本、設定與任務類型大幅變動，所有商標與模型名稱歸其各自擁有者所有。
