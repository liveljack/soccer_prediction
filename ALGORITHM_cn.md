# 足球预测系统 — 算法原理与实现

> 本文档讲解完整预测流程：数据流、四个基础模型、集成融合、决策策略、关键工程细节与评估。所有引用均指向实际源码。

---

## 一、整体架构与数据流

入口 [main.py](main.py) → [PredictionPipeline](src/pipeline/predictor.py) 编排全流程：

```
DataCollector 加载 results.csv (Kaggle 国际赛 1872-2026)
   → 过滤最近 10 年 (2016+)                        predictor.py:72
   → ensemble.train(matches)                         4 步训练
       1. Elo 按时间序列构建评分
       2. Poisson (Dixon-Coles) MLE 拟合攻防参数
       3. FeatureBuilder 构特征 (仅用赛前数据) → ML 训练 (TimeSeriesSplit 5折)
       4. 验证集上网格搜索集成权重
       → 最后用全量数据重训一遍用于生产
   → save 到 temp/trained_models/
预测时: Elo + Poisson + ML 概率 → 加权融合 → 中立场对称化 → 决策策略 → (可选)GLM 分析
```

时间切分严格按时间（[ensemble.py:79](src/models/ensemble.py#L79)）：80% 训练 / 20% 验证，验证集是时间上靠后的比赛，模型在训练时完全没见过——这是 61.5% 那个数字的评估前提。

---

## 二、四个基础模型

### 2.1 Elo 评分系统（[src/models/elo.py](src/models/elo.py)）

基于 World Football Elo Ratings，核心公式（[elo.py:123](src/models/elo.py#L123)）：

```
期望得分  E_home = 1 / (1 + 10^(-dr/400))
其中 dr = rating_home - rating_away  (+50 主场优势 若非中立)
```

关键策略：

- **赛事权重**（[elo.py:36](src/models/elo.py#L36)）：世界杯 60、洲际杯 50、预选赛/欧国联 40、联合会杯 50、友谊赛 20。K 因子 = `15 × count_factor × goal_diff_mult × (tournament_weight/40)`（[elo.py:104](src/models/elo.py#L104)）。大赛结果对评分影响是友谊赛的 3 倍。
- **净胜球放大**（[elo.py:47](src/models/elo.py#L47)）：2 球 ×1.5、3 球 ×1.75、4 球 ×1.875，再每球 +0.125。大比分屠杀移动更多分。
- **新队加速**：比赛数 <5 时 count_factor=1.5，让新队快速收敛。
- **平局概率建模**（[elo.py:189](src/models/elo.py#L189)）：`P(draw) = 0.28 × exp(-|dr|/400)`——实力相等时平局峰 ~28%，差距越大衰减。然后 `home_win = E_home - draw/2`，`away_win = (1-E_home) - draw/2`。
- **时间衰减**（[elo.py:204](src/models/elo.py#L204)）：长期不比赛向初始分 1500 回归：`rating×exp(-0.03×days/365) + 1500×(1-...)`。

### 2.2 Dixon-Coles Poisson 进球模型（[src/models/poisson.py](src/models/poisson.py)）

把每队进球数建模为独立 Poisson，期望进球（[poisson.py:72](src/models/poisson.py#L72)）：

```
λ_home = attack_home × defense_away × avg_home_goals × home_adv(1.15 若非中立)
λ_away = attack_away × defense_home × avg_away_goals
```

attack/defense 是相对基线的倍率（均值约束=1）。λ 截断到 [0.1, 6.0]。

**Dixon-Coles 低比分修正**（[poisson.py:81](src/models/poisson.py#L81)）：独立 Poisson 会低估 0-0/1-0/0-1/1-1，用 τ 修正：
- 0-0: `1 - ρ·λh·λa`
- 0-1: `1 + ρ·λh`　1-0: `1 + ρ·λa`　1-1: `1 - ρ`
- 其它: 1

ρ 默认 -0.13（负值 → 提高 0-0/1-1 概率，降低 1-0/0-1）。

**拟合**（[poisson.py:203](src/models/poisson.py#L203)）：最大似然（L-BFGS-B 最小化负对数似然），带**时间衰减权重** `exp(-0.03×days/365)`（近期比赛权重更高），并用惩罚项约束 `mean(attack)=mean(defense)=1` 保证可识别。比分概率 = `Poisson_pmf(i,λh)×Poisson_pmf(j,λa)×τ`，再归一化累加成胜/平/负。

### 2.3 XGBoost + LightGBM（[src/models/ml_predictor.py](src/models/ml_predictor.py)）

两个梯度提升树，配置（[config.py:41](src/utils/config.py#L41)）：500 棵树、max_depth=6、lr=0.03、subsample/colsample=0.75、L1(0.1)+L2(1.0) 正则、multi:softprob。

- **时序交叉验证** TimeSeriesSplit 5 折（[ml_predictor.py:110](src/models/ml_predictor.py#L110)），报告 XGB/LGBM 各自 CV 准确率。
- **预测时取两者平均**（[ml_predictor.py:259](src/models/ml_predictor.py#L259)）：`proba = (xgb_proba + lgbm_proba)/2`，作为一个"ML 模型"输出。

### 2.4 特征工程 73 个特征（[src/features/feature_builder.py](src/features/feature_builder.py)）

| 类别 | 内容 |
|------|------|
| Elo (7) | elo_diff/ratio、Elo 三项胜平负概率 |
| Poisson (7) | Poisson 三项概率、期望进/失球、期望总进球、期望净胜球 |
| 近期状态 (24) | 主客队各自近 5/10 场的胜/平/负率、净胜球、进/失球均值 |
| 主客场状态 (6) | 主队主场、客队客场的胜率/进失球 |
| 交锋 H2H (5) | 近 10 次交手胜平负率、场均进球 |
| 进球趋势 (8) | 近 5/10 场场均进失球、零封率 |
| 对比 (4) | form_diff、净胜球差、攻击力差、防守力差 |
| 动量 (2) | 指数加权近期战绩（越近权重越高）|
| 上下文 (3) | is_friendly、is_neutral、距上次比赛天数 |

---

## 三、集成融合策略

**加权平均**（[ensemble.py:310](src/models/ensemble.py#L310)）。注意一个实现细节：ML 预测器内部已把 XGB⊕LGBM 平均成一个"xgboost"桶，`_combine_predictions` 又把 `xgboost` 权重和 `lightgbm` 权重合并到这个桶（[ensemble.py:321](src/models/ensemble.py#L321)）。所以实际是 **3 桶加权**：Elo / Poisson / (XGB⊕LGBM)。

**权重不是手定的，是验证集网格搜索出来的**（[ensemble.py:455](src/models/ensemble.py#L455)）：12 组候选权重，以 Poisson-heavy 为主（因为 Poisson 是最强单模型 ~61.6%），在验证集上跑准确率取最优。README 报告的最优权重 Elo 0.15 / Poisson 0.40 / XGB 0.30 / LGBM 0.15 就是这么选出来的（[config.py:69](src/utils/config.py#L69) 的默认值 0.20/0.45/0.20/0.15 只是初值，会被覆盖）。

---

## 四、决策策略：概率 → 单一预测

融合得到 P(主胜/平/客胜) 后，怎么转成一个预测结果（[ensemble.py:231](src/models/ensemble.py#L231)）：

| 策略 | 逻辑 | 适用 |
|------|------|------|
| `argmax`（默认）| 取最高概率 | 正常平局率(~23%)，稳健，历史 61.5% |
| `draw_aware` | 见下 | 高平局率赛事（世界杯小组赛）|

**draw_aware 规则**（[ensemble.py:245](src/models/ensemble.py#L245)）：只有平局"真正具竞争力"才预测平局——
- `P(平) ≥ 0.18` **且** `P(平) ≥ 0.5×max(主胜,客胜)` → 预测平局
- 否则若前三概率极度接近（top-2 差 <0.12 且同上条件）→ 平局
- 否则 argmax

这避免了"一方明显占优(如 64%主胜/21%平)还硬判平局"。**这是真实权衡**：世界杯 35%→55%，但历史正常数据 61.5%→51.3%，所以只用于已知高平局率阶段。

---

## 五、关键工程细节（这些是准确率的真正来源）

1. **防数据泄漏**（[feature_builder.py:69](src/features/feature_builder.py#L69)）：每次 `build_features` 开头重置 `_team_stats`，且每场比赛**先建特征、再用该场结果更新统计**。即特征只用"赛前可得"的数据。README 提到的"46%→61%"修复就是这个——之前不重置导致多次调用时重复累计，特征全错。

2. **中立场对称化**（[ensemble.py:176](src/models/ensemble.py#L176)）：中立场比赛主客顺序是任意的，所以 `predict(A,B)` 和 `predict(B,A)` 交换后取平均：
   ```
   P(主胜) = (P(A胜|A,B) + P(B胜|B,A)) / 2
   ```
   消除顺序偏差，客胜召回 61%→65%。

3. **时间衰减贯穿三处**：Elo 评分回归、Poisson MLE 样本权重、都用 `exp(-0.03×days/365)`——更重视近期表现。

4. **生产重训**（[ensemble.py:121](src/models/ensemble.py#L121)）：权重在验证集选完后，用**全量数据**重训 Elo/Poisson/ML，让生产模型用上最新比赛。

5. **fallback**：ML 预测失败时回退到 Elo 概率（[ensemble.py:225](src/models/ensemble.py#L225)）；Poisson 优化失败回退到简单均值估计（[poisson.py:314](src/models/poisson.py#L314)）。

---

## 六、LLM 分析层（[src/analysis/llm_analyzer.py](src/analysis/llm_analyzer.py)）

GLM-5 经 Anthropic 客户端调用（[config.py:9](src/utils/config.py#L9)，temperature 0.3 / max_tokens 4096），把上面的统计预测（概率、Elo、期望进球、模型一致率）喂给大模型生成中文赛前分析（实力对比/攻防/关键因素）。**它是解释层，不参与概率计算**——所以 `use_llm=False` 时预测结果完全一致，只是少了文字报告。

---

## 七、评估指标：RPS

用 **Ranked Probability Score**（[helpers.py:66](src/utils/helpers.py#L66)），对有序结果（主胜>平>客胜）惩罚"离正确答案越远越重"的预测，比单纯准确率更能反映校准质量。实现是累积概率差的平方的 `np.mean`（÷3，注意不是标准 RPS 的 ÷2，所以数值偏低）。越低越好。

---

## 八、诚实的瓶颈

- **平局是硬瓶颈**：3 分类足球预测学术上限 ~55-62%，实力相近时平局仅 25-30%，且高度随机。这是 65% 难以稳定达成的根本原因，不是算法问题。
- **纯结果数据**：没用 xG/球员/阵容，form 特征靠进球数（高方差噪声）。要再提升需更丰富数据。
- **draw_aware 是场景专用**：别在常规赛事上用，会退化。
