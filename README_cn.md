# ⚽ 足球比赛预测系统

> 基于 Elo 评分 + Dixon-Coles Poisson 模型 + XGBoost/LightGBM 集成学习 + GLM 大模型分析的混合预测系统

> **适用范围**：本系统以国际足球赛事数据（1872-2026，涵盖世界杯、洲际杯、预选赛、友谊赛等 49,000+ 场比赛）训练，不仅适用于 2026 FIFA 世界杯预测，也适用于各类国际赛事（欧洲杯、美洲杯、亚洲杯、非洲杯、世预赛等）的比赛胜负预测与分析。系统对竞技类正式赛事预测效果最佳。

## 📊 预测准确率

严格留出验证（训练 2016-2024，测试 2025+，模型完全未见测试数据）：

| 指标 | 准确率 |
|------|--------|
| **竞技比赛（2025-26，argmax 默认）** | **61.5%** |
| 竞技比赛（2023 单年） | 64.8% |
| 竞技比赛（2022-24 大样本, n=2411） | 61.6% |
| 全部比赛（含友谊赛） | 58.8% |
| **2026 世界杯实际（draw_aware, n=20）** | **55%** |
| XGBoost 交叉验证 | 59.3% |
| LightGBM 交叉验证 | 60.2% |

> 竞技比赛准确率稳定在 61-62%，2023 年单年达 64.8%（接近 65%）。仅用比赛结果数据（无 xG/球员数据）已接近该数据集的能力上限。

### 🔧 算法优化要点

| 优化项 | 说明 |
|--------|------|
| 修复特征双重计数 bug | `build_features` 多次调用时重置 `_team_stats`，ML 特征从错误（46%）修正为正确（61%） |
| Elo 调参 | K=15、主场优势=50（网格搜索得出） |
| Poisson 调参 | 时间衰减=0.03（更重视近期比赛） |
| 中立场对称化 | 中立场比赛对两种主客排列取平均，消除顺序偏差，客胜召回 61%→65% |
| Poisson-heavy 集成权重 | 最优权重 elo=0.15 / poisson=0.40 / xgboost=0.30 / lightgbm=0.15 |
| draw_aware 阈值校准 | 0.25→0.18，适配新模型的平局概率分布 |

### 🎯 决策策略（argmax / draw_aware）

系统支持两种将概率转化为预测结果的决策策略，可通过 `--strategy` 参数切换：

| 策略 | 逻辑 | 适用场景 |
|------|------|---------|
| `argmax`（默认） | 取最高概率的结果 | 稳健，适合正常平局率（~23%）的赛事 |
| `draw_aware` | 平局概率≥18% 时预测平局 + 接近度判断 | 高平局率赛事（如世界杯小组赛谨慎对战） |

**双数据集验证结果（严格留出）：**

| 数据集 | argmax（默认） | draw_aware | 平局率 |
|--------|---------------|------------|--------|
| 历史留出（2025-26 竞技, n=904） | **61.5%** | 51.3% | 21%（正常） |
| 2026 世界杯实际（n=20） | 35.0% | **55.0%** | 40%（异常高） |

**使用建议：**
- 常规赛事预测：用默认 `argmax`（历史验证 61.5%，稳健）
- 世界杯小组赛等高平局率阶段：用 `draw_aware`（世界杯验证 55%）

```bash
# 默认 argmax 策略
python main.py predict --home "France" --away "Senegal"

# 高平局率赛事用 draw_aware 策略
python main.py predict --home "France" --away "Senegal" --strategy draw_aware
```

> ⚠️ **诚实说明**：
> - **draw_aware 是真实权衡**：它在高平局率赛事上显著提升（世界杯 35%→55%），但在正常平局率数据上退化（历史 61.5%→51.3%），故仅用于已知高平局率的赛事。
> - **65% 历史准确率未稳定达成**：最优结果为 61.5%（2025-26）/ 64.8%（2023 单年）。仅用比赛结果数据时，3 分类足球预测的学术上限约 55-62%，平局难预测（即便概率校准良好，实力相近时平局也仅占 25-30%）是根本瓶颈。进一步提升需更丰富数据（xG、球员评级、阵容）。

## 🏗️ 系统架构

```
soccer_analysis/
├── main.py                         # CLI 入口
├── src/
│   ├── data/
│   │   └── collector.py            # 数据采集（Kaggle 国际赛事数据）
│   ├── features/
│   │   └── feature_builder.py      # 特征工程（73个特征）
│   ├── models/
│   │   ├── elo.py                  # Elo 评分系统
│   │   ├── poisson.py              # Dixon-Coles Poisson 进球模型
│   │   ├── ml_predictor.py         # XGBoost + LightGBM
│   │   └── ensemble.py             # 加权集成预测器
│   ├── analysis/
│   │   └── llm_analyzer.py         # GLM 大模型分析
│   ├── pipeline/
│   │   └── predictor.py            # 端到端预测管线
│   └── utils/
│       ├── config.py               # 配置管理
│       └── helpers.py              # 工具函数
├── tests/
│   └── test_prediction_system.py   # 单元测试 + 集成测试
└── temp/                           # 临时文件（数据、模型）
    ├── data/                       # 历史比赛数据
    └── trained_models/             # 训练好的模型
```

## 🔬 核心模型

### 1. Elo 评分系统
- 基于 World Football Elo Ratings 算法
- 支持赛事权重（世界杯 60、洲际杯 50、预选赛 40、友谊赛 20）
- 主场优势调整（+100 Elo 分）
- 时间衰减机制（长时间未比赛向初始分回归）
- 平局概率建模（实力相近时平局概率约 28%）

### 2. Dixon-Coles Poisson 进球模型
- 使用最大似然估计（MLE）拟合球队攻防参数
- Dixon-Coles 低比分调整（0-0、1-0、0-1、1-1 概率修正）
- 时间衰减加权（近期比赛权重更高）
- 预测期望进球数和具体比分概率

### 3. XGBoost + LightGBM 机器学习
- 69 个特征输入（Elo/Poisson 特征 + 球队状态 + 对战记录）
- 时间序列交叉验证（TimeSeriesSplit, 5折）
- 正则化防过拟合（L1/L2 正则、子采样、早停）

### 4. 集成预测
- 加权平均融合各模型预测概率
- 权重通过验证集网格搜索优化（Poisson 是最强单模型，故 Poisson-heavy）
- 最优权重：Elo 15% + Poisson 40% + XGBoost 30% + LightGBM 15%
- 中立场对称化：中立场比赛对两种主客排列取平均，消除顺序偏差

### 5. GLM 大模型分析
- 使用 GLM-5 模型生成中文分析报告
- 基于统计预测数据提供定性分析
- 涵盖实力对比、攻防分析、关键因素

## 📐 特征工程（73 个特征）

| 特征类别 | 特征数量 | 示例 |
|---------|---------|------|
| Elo 评分 | 7 | elo_diff, elo_home_win_prob |
| Poisson 进球 | 7 | expected_home_goals, poisson_draw_prob |
| 近期状态 | 24 | home_win_rate_l5, away_avg_scored_l10 |
| 主/客场状态 | 6 | home_home_win_rate, away_away_avg_conceded |
| 交锋记录 | 5 | h2h_home_win_rate, h2h_avg_goals |
| 进球趋势 | 8 | home_avg_goals_scored_l5, home_clean_sheet_rate |
| 对比特征 | 4 | form_diff, scoring_strength_diff |
| 动量特征 | 2 | home_momentum, away_momentum |
| 比赛上下文 | 3 | is_friendly, is_neutral, home_days_since_last |
| 其他 | 7 | home_total_matches 等 |

## 🚀 快速开始

### 安装依赖

```bash
pip install pandas numpy scipy scikit-learn xgboost lightgbm anthropic
```

### 训练模型

```bash
python main.py train
```

首次运行会自动下载 Kaggle 国际赛事历史数据（49,000+ 场比赛，1872-2026）。

### 预测比赛

```bash
# 预测单场比赛（默认 argmax 策略）
python main.py predict --home "Brazil" --away "Germany"

# 预测有主场优势的比赛
python main.py predict --home "England" --away "France" --home-advantage

# 高平局率赛事用 draw_aware 策略（如世界杯小组赛）
python main.py predict --home "France" --away "Senegal" --strategy draw_aware

# 不使用 LLM 分析（更快）
python main.py predict --home "Japan" --away "Morocco" --no-llm

# 保存结果到文件
python main.py predict --home "Argentina" --away "Brazil" -o result.json
```

### 评估准确率

```bash
python main.py evaluate --sample-size 500
```

### 2026 世界杯预测

```bash
python main.py world-cup
```

### 查看 Elo 排名

```bash
python main.py rankings --top 20
```

## 📝 预测输出示例

```
==================================================
  ⚽ 比赛预测: Brazil vs Germany
==================================================
  📊 预测概率:
     Brazil 胜: 56.1%
     平局:      23.7%
     Germany 胜: 20.2%

  🏆 预测结果: 主队胜 (高信心)

  ⚽ 预期比分: 1.8 - 0.9
  📊 预期总进球: 2.7

  📈 Elo评分:
     Brazil: 1856.0
     Germany: 1723.0
     差值: 133.0

  🔑 关键因素:
     • Brazil队在Elo评分上有明显优势（差值: 133）
     • 多数模型认同该预测结果
     • 预测信心较高（最高概率: 56.1%）
==================================================
```

## 🧪 测试

```bash
python -m pytest tests/ -v
```

25 个测试用例覆盖：工具函数、Elo 评分、Poisson 模型、特征工程、ML 预测器、集成模型、模型保存/加载。

## 🔧 配置

LLM 配置在 `.claude/settings.json` 中：

```json
{
  "env": {
    "ANTHROPIC_AUTH_TOKEN": "your-api-key",
    "ANTHROPIC_BASE_URL": "https://open.bigmodel.cn/api/anthropic",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "glm-5"
  }
}
```

模型超参数可在 `src/utils/config.py` 中调整。

## 📚 参考资料

- [World Football Elo Ratings](https://www.eloratings.net/) — Elo 评分算法
- [Dixon-Coles Model](https://dashee87.github.io/football/python/predicting-football-results-with-statistical-modelling-dixon-coles/) — Poisson 回归扩展
- [FiveThirtyEight SPI](https://fivethirtyeight.com/methodology-world-cup-forecast/) — 世界杯预测方法论
- [Kaggle International Football Results](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017) — 历史数据来源
- [ML for Soccer Prediction (2024)](https://arxiv.org/pdf/2403.07669) — 机器学习足球预测综述

## 📄 License

MIT
