# Soccer Prediction System — Algorithm & Implementation

> This document explains the full prediction pipeline: data flow, the four base models, ensemble fusion, decision strategies, key engineering details, and evaluation. All references point to the actual source files.

---

## 1. Overall Architecture & Data Flow

Entry point [main.py](main.py) → [PredictionPipeline](src/pipeline/predictor.py) orchestrates the whole flow:

```
DataCollector loads results.csv (Kaggle international matches, 1872–2026)
   → filter to last 10 years (2016+)                        predictor.py:72
   → ensemble.train(matches)                                 4-step training
       1. Elo: build ratings chronologically from history
       2. Poisson (Dixon-Coles): MLE-fit attack/defense params
       3. FeatureBuilder: per-match features (past data only) → ML train (TimeSeriesSplit 5-fold)
       4. Grid-search ensemble weights on the validation set
       → final retrain on ALL data for production
   → save to temp/trained_models/
Predict: Elo + Poisson + ML probs → weighted fuse → neutral-venue symmetrize
       → decision strategy → (optional) GLM analysis
```

The train/validation split is strictly chronological ([ensemble.py:79](src/models/ensemble.py#L79)): 80% train / 20% validation, where validation is the later matches the model never saw during training. This is the premise behind the 61.5% figure.

---

## 2. The Four Base Models

### 2.1 Elo Rating System ([src/models/elo.py](src/models/elo.py))

Based on World Football Elo Ratings. Core formula ([elo.py:123](src/models/elo.py#L123)):

```
Expected score   E_home = 1 / (1 + 10^(-dr/400))
where dr = rating_home - rating_away  (+50 home advantage if not neutral)
```

Key strategies:

- **Tournament weights** ([elo.py:36](src/models/elo.py#L36)): World Cup 60, continental cup 50, qualifier/Nations League 40, Confederations Cup 50, friendly 20. The K-factor = `15 × count_factor × goal_diff_mult × (tournament_weight/40)` ([elo.py:104](src/models/elo.py#L104)). A World Cup result moves ratings ~3× more than a friendly.
- **Goal-difference multiplier** ([elo.py:47](src/models/elo.py#L47)): 2 goals ×1.5, 3 goals ×1.75, 4 goals ×1.875, then +0.125 per goal. Big wins shift ratings more.
- **New-team acceleration**: `count_factor = 1.5` when a team has played <5 matches, so new teams converge faster.
- **Draw probability model** ([elo.py:189](src/models/elo.py#L189)): `P(draw) = 0.28 × exp(-|dr|/400)` — peaks at ~28% when teams are equal, decays as the gap grows. Then `home_win = E_home - draw/2`, `away_win = (1-E_home) - draw/2`.
- **Time decay** ([elo.py:204](src/models/elo.py#L204)): long-inactive teams regress toward the initial rating 1500: `rating×exp(-0.03×days/365) + 1500×(1-...)`.

### 2.2 Dixon-Coles Poisson Goal Model ([src/models/poisson.py](src/models/poisson.py))

Each team's goals are modeled as independent Poisson variables. Expected goals ([poisson.py:72](src/models/poisson.py#L72)):

```
λ_home = attack_home × defense_away × avg_home_goals × home_adv (1.15 if not neutral)
λ_away = attack_away × defense_home × avg_away_goals
```

`attack`/`defense` are multipliers relative to baseline (mean constrained to 1). λ is clipped to [0.1, 6.0].

**Dixon-Coles low-score correction** ([poisson.py:81](src/models/poisson.py#L81)): independent Poisson underestimates 0-0/1-0/0-1/1-1, so a τ factor adjusts them:
- 0-0: `1 - ρ·λh·λa`
- 0-1: `1 + ρ·λh`　1-0: `1 + ρ·λa`　1-1: `1 - ρ`
- otherwise: 1

ρ defaults to -0.13 (negative → boosts 0-0/1-1, lowers 1-0/0-1).

**Fitting** ([poisson.py:203](src/models/poisson.py#L203)): maximum likelihood (L-BFGS-B minimizes negative log-likelihood), with **time-decay weights** `exp(-0.03×days/365)` (recent matches weighted higher) and a penalty constraining `mean(attack)=mean(defense)=1` for identifiability. Scoreline probability = `Poisson_pmf(i,λh)×Poisson_pmf(j,λa)×τ`, then summed into win/draw/loss and normalized.

### 2.3 XGBoost + LightGBM ([src/models/ml_predictor.py](src/models/ml_predictor.py))

Two gradient-boosted tree models. Config ([config.py:41](src/utils/config.py#L41)): 500 trees, max_depth=6, lr=0.03, subsample/colsample=0.75, L1(0.1)+L2(1.0) regularization, multi:softprob.

- **Time-series cross-validation** TimeSeriesSplit 5-fold ([ml_predictor.py:110](src/models/ml_predictor.py#L110)); reports per-model CV accuracy.
- **At prediction time the two are averaged** ([ml_predictor.py:259](src/models/ml_predictor.py#L259)): `proba = (xgb_proba + lgbm_proba)/2`, emitted as a single "ML model" output.

### 2.4 Feature Engineering — 73 features ([src/features/feature_builder.py](src/features/feature_builder.py))

| Category | Content |
|----------|---------|
| Elo (7) | elo_diff/ratio, Elo win/draw/loss probabilities |
| Poisson (7) | Poisson probabilities, expected goals for/against/total/diff |
| Recent form (24) | Each team's last-5/10: win/draw/loss rate, goal diff, avg scored/conceded |
| Venue form (6) | Home team at home, away team away: win rate, scored/conceded |
| Head-to-head (5) | Last-10 H2H: win/draw/loss rate, avg goals |
| Goal trends (8) | Last-5/10 avg scored/conceded, clean-sheet rate |
| Comparative (4) | form_diff, goal_diff_form_diff, scoring_strength_diff, defensive_strength_diff |
| Momentum (2) | Exponentially weighted recent results (more recent = higher weight) |
| Context (3) | is_friendly, is_neutral, days since last match |

---

## 3. Ensemble Fusion Strategy

**Weighted average** ([ensemble.py:310](src/models/ensemble.py#L310)). Implementation detail: the ML predictor already averages XGB⊕LGBM into one "xgboost" bucket, and `_combine_predictions` further merges the `xgboost` and `lightgbm` weights into that bucket ([ensemble.py:321](src/models/ensemble.py#L321)). So the effective fusion is **3 weighted buckets**: Elo / Poisson / (XGB⊕LGBM).

**Weights are not hand-set — they are grid-searched on the validation set** ([ensemble.py:455](src/models/ensemble.py#L455)): 12 candidate weight sets, Poisson-heavy (because Poisson is the strongest single model ~61.6%), picking the best by validation accuracy. The README's optimal weights Elo 0.15 / Poisson 0.40 / XGB 0.30 / LGBM 0.15 are selected this way (note [config.py:69](src/utils/config.py#L69) defaults 0.20/0.45/0.20/0.15 are only an initial value, overwritten by the search).

---

## 4. Decision Strategy: Probabilities → Single Prediction

After fusion yields P(home_win/draw/away_win), it is converted to one predicted outcome ([ensemble.py:231](src/models/ensemble.py#L231)):

| Strategy | Logic | Use case |
|----------|-------|----------|
| `argmax` (default) | Pick the highest probability | Normal draw rate (~23%); robust; 61.5% historical |
| `draw_aware` | See below | High-draw-rate events (World Cup group stage) |

**draw_aware rule** ([ensemble.py:245](src/models/ensemble.py#L245)) — predict draw only when it is genuinely competitive:
- `P(draw) ≥ 0.18` **AND** `P(draw) ≥ 0.5 × max(home_win, away_win)` → predict draw
- else if the top outcomes are nearly tied (top-2 diff <0.12, same conditions) → draw
- else argmax

This avoids wrongly predicting draw when one side clearly dominates (e.g. 64% home / 21% draw). **This is a genuine trade-off**: World Cup 35%→55%, but normal-rate historical data degrades 61.5%→51.3%, so use it only for known high-draw-rate stages.

---

## 5. Key Engineering Details (the real source of accuracy)

1. **Data-leakage prevention** ([feature_builder.py:69](src/features/feature_builder.py#L69)): `_team_stats` is reset at the start of every `build_features` call, and for each match features are built **before** that match's result updates the stats — i.e. features use only data available before the match. The "46%→61%" fix in the README is exactly this: without the reset, repeated calls double-counted stats and corrupted the features.

2. **Neutral-venue symmetrization** ([ensemble.py:176](src/models/ensemble.py#L176)): for neutral matches the home/away ordering is arbitrary, so `predict(A,B)` and the swapped `predict(B,A)` are averaged:
   ```
   P(home_win) = (P(A wins | A,B) + P(B wins | B,A)) / 2
   ```
   This removes ordering bias; away-win recall 61%→65%.

3. **Time decay in three places**: Elo rating regression, Poisson MLE sample weights, both `exp(-0.03×days/365)` — recency is weighted throughout.

4. **Production retrain** ([ensemble.py:121](src/models/ensemble.py#L121)): after weights are chosen on validation, Elo/Poisson/ML are retrained on **all data** so the production model uses the latest matches.

5. **Fallbacks**: if ML prediction fails, fall back to Elo probabilities ([ensemble.py:225](src/models/ensemble.py#L225)); if Poisson optimization fails, fall back to a simple mean estimate ([poisson.py:314](src/models/poisson.py#L314)).

---

## 6. LLM Analysis Layer ([src/analysis/llm_analyzer.py](src/analysis/llm_analyzer.py))

GLM-5 is called via the Anthropic client ([config.py:9](src/utils/config.py#L9), temperature 0.3 / max_tokens 4096). It feeds the statistical prediction (probabilities, Elo, expected goals, model agreement) to the LLM to generate a Chinese pre-match analysis (strength comparison / attack-defense / key factors). **It is an explanation layer and does not participate in probability computation** — with `use_llm=False` the prediction is identical, only the text report is missing.

---

## 7. Evaluation Metric: RPS

Uses the **Ranked Probability Score** ([helpers.py:66](src/utils/helpers.py#L66)), which for ordered outcomes (home_win > draw > away_win) penalizes predictions that are further from the truth more heavily — a better calibration signal than raw accuracy. The implementation is `np.mean` of squared cumulative-probability differences (÷3, not the standard RPS ÷2, so values read lower). Lower is better.

---

## 8. Honest Bottlenecks

- **Draws are the hard bottleneck**: the academic ceiling for 3-way soccer prediction is ~55–62%; when teams are evenly matched draws are only 25–30% and highly stochastic. This is the fundamental reason 65% is not stably reached — not an algorithm flaw.
- **Results-only data**: no xG / player / lineup data, so form features rely on goals (high-variance noise). Further gains need richer data.
- **draw_aware is scenario-specific**: do not use it on regular competitions — it degrades accuracy there.
