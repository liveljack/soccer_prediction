# ⚽ Soccer Match Prediction System

> A hybrid prediction system combining Elo ratings + Dixon-Coles Poisson model + XGBoost/LightGBM ensemble learning + GLM LLM analysis

> **Scope**: Trained on international football data (1872–2026, covering World Cups, continental cups, qualifiers, friendlies — 49,000+ matches). The system is not limited to 2026 FIFA World Cup forecasting; it applies to match outcome prediction and analysis across all kinds of international competitions (UEFA Euro, Copa América, Asian Cup, Africa Cup of Nations, World Cup qualifiers, etc.). It performs best on competitive official fixtures.

## 📊 Prediction Accuracy

Strict hold-out validation (train 2016–2024, test 2025+, models never see test data):

| Metric | Accuracy |
|--------|----------|
| **Competitive matches (2025-26, default argmax)** | **61.5%** |
| Competitive matches (2023 single year) | 64.8% |
| Competitive matches (2022-24 large sample, n=2411) | 61.6% |
| All matches (incl. friendlies) | 58.8% |
| **2026 World Cup actual (draw_aware, n=20)** | **55%** |
| XGBoost cross-validation | 59.3% |
| LightGBM cross-validation | 60.2% |

> Competitive-match accuracy holds steady at 61–62%, reaching 64.8% for 2023 alone (near 65%). Using only match-result data (no xG / player data), this is close to the ceiling for this dataset.

### 🔧 Algorithm Optimization Highlights

| Optimization | Description |
|--------------|-------------|
| Fixed feature double-counting bug | `build_features` resets `_team_stats` across calls; ML features corrected from wrong (46%) to correct (61%) |
| Elo tuning | K=15, home advantage=50 (grid-searched) |
| Poisson tuning | Time decay=0.03 (more weight on recent matches) |
| Neutral-venue symmetrization | Average over both home/away orderings for neutral matches, removing order bias; away-win recall 61%→65% |
| Poisson-heavy ensemble weights | Optimal weights elo=0.15 / poisson=0.40 / xgboost=0.30 / lightgbm=0.15 |
| draw_aware threshold calibration | 0.25→0.18, adapted to the new model's draw-probability distribution |

### 🎯 Decision Strategies (argmax / draw_aware)

The system supports two strategies for converting probabilities into a predicted outcome, switchable via the `--strategy` flag:

| Strategy | Logic | Use case |
|----------|-------|----------|
| `argmax` (default) | Pick the highest-probability outcome | Robust; suited to normal draw-rate (~23%) competitions |
| `draw_aware` | Predict draw when P(draw)≥18% + closeness check | High draw-rate events (e.g. cautious World Cup group-stage games) |

**Two-dataset validation results (strict hold-out):**

| Dataset | argmax (default) | draw_aware | Draw rate |
|---------|------------------|------------|-----------|
| Historical hold-out (2025-26 competitive, n=904) | **61.5%** | 51.3% | 21% (normal) |
| 2026 World Cup actual (n=20) | 35.0% | **55.0%** | 40% (abnormally high) |

**Usage advice:**
- Regular competitions: use default `argmax` (historically validated at 61.5%, robust)
- High draw-rate stages such as World Cup group stage: use `draw_aware` (World Cup validation 55%)

```bash
# Default argmax strategy
python main.py predict --home "France" --away "Senegal"

# draw_aware strategy for high draw-rate events
python main.py predict --home "France" --away "Senegal" --strategy draw_aware
```

> ⚠️ **Honest notes**:
> - **draw_aware is a genuine trade-off**: it improves substantially on high draw-rate events (World Cup 35%→55%) but degrades on normal draw-rate data (historical 61.5%→51.3%), so use it only for events known to have a high draw rate.
> - **65% historical accuracy not stably achieved**: best results are 61.5% (2025-26) / 64.8% (2023 single year). With only match-result data, the academic ceiling for 3-way football prediction is ~55-62%; draws are inherently hard to predict (even with well-calibrated probabilities, draws only account for 25-30% when teams are evenly matched), which is the fundamental bottleneck. Further gains require richer data (xG, player ratings, lineups).

## 🏗️ System Architecture

```
soccer_analysis/
├── main.py                         # CLI entry point
├── src/
│   ├── data/
│   │   └── collector.py            # Data collection (Kaggle international data)
│   ├── features/
│   │   └── feature_builder.py      # Feature engineering (73 features)
│   ├── models/
│   │   ├── elo.py                  # Elo rating system
│   │   ├── poisson.py              # Dixon-Coles Poisson goal model
│   │   ├── ml_predictor.py         # XGBoost + LightGBM
│   │   └── ensemble.py             # Weighted ensemble predictor
│   ├── analysis/
│   │   └── llm_analyzer.py         # GLM LLM analysis
│   ├── pipeline/
│   │   └── predictor.py            # End-to-end prediction pipeline
│   └── utils/
│       ├── config.py               # Configuration management
│       └── helpers.py              # Utility functions
├── tests/
│   └── test_prediction_system.py   # Unit + integration tests
└── temp/                           # Temporary files (data, models)
    ├── data/                       # Historical match data
    └── trained_models/             # Trained models
```

## 🔬 Core Models

### 1. Elo Rating System
- Based on the World Football Elo Ratings algorithm
- Tournament weights (World Cup 60, continental cup 50, qualifier 40, friendly 20)
- Home advantage adjustment (+100 Elo points)
- Time-decay mechanism (long-inactive teams regress toward the initial rating)
- Draw probability modeling (~28% when teams are evenly matched)

### 2. Dixon-Coles Poisson Goal Model
- Maximum likelihood estimation (MLE) to fit team attack/defense parameters
- Dixon-Coles low-score adjustment (probability correction for 0-0, 1-0, 0-1, 1-1)
- Time-decay weighting (recent matches weighted higher)
- Predicts expected goals and specific scoreline probabilities

### 3. XGBoost + LightGBM Machine Learning
- 69 input features (Elo/Poisson features + team form + head-to-head records)
- Time-series cross-validation (TimeSeriesSplit, 5 folds)
- Regularization to prevent overfitting (L1/L2 regularization, subsampling, early stopping)

### 4. Ensemble Prediction
- Weighted average fusion of each model's predicted probabilities
- Weights optimized via validation-set grid search (Poisson is the strongest single model, hence Poisson-heavy)
- Optimal weights: Elo 15% + Poisson 40% + XGBoost 30% + LightGBM 15%
- Neutral-venue symmetrization: average over both home/away orderings for neutral matches to remove order bias

### 5. GLM LLM Analysis
- Uses the GLM-5 model to generate analysis reports
- Provides qualitative analysis grounded in the statistical prediction data
- Covers strength comparison, attack/defense analysis, key factors

## 📐 Feature Engineering (73 features)

| Feature category | Count | Examples |
|------------------|-------|----------|
| Elo ratings | 7 | elo_diff, elo_home_win_prob |
| Poisson goals | 7 | expected_home_goals, poisson_draw_prob |
| Recent form | 24 | home_win_rate_l5, away_avg_scored_l10 |
| Home/away form | 6 | home_home_win_rate, away_away_avg_conceded |
| Head-to-head | 5 | h2h_home_win_rate, h2h_avg_goals |
| Goal trends | 8 | home_avg_goals_scored_l5, home_clean_sheet_rate |
| Comparison features | 4 | form_diff, scoring_strength_diff |
| Momentum features | 2 | home_momentum, away_momentum |
| Match context | 3 | is_friendly, is_neutral, home_days_since_last |
| Other | 7 | home_total_matches, etc. |

## 🚀 Quick Start

### Install dependencies

```bash
pip install pandas numpy scipy scikit-learn xgboost lightgbm anthropic
```

### Train models

```bash
python main.py train
```

The first run automatically downloads historical Kaggle international match data (49,000+ matches, 1872–2026).

### Predict matches

```bash
# Predict a single match (default argmax strategy)
python main.py predict --home "Brazil" --away "Germany"

# Predict a match with home advantage
python main.py predict --home "England" --away "France" --home-advantage

# draw_aware strategy for high draw-rate events (e.g. World Cup group stage)
python main.py predict --home "France" --away "Senegal" --strategy draw_aware

# Skip LLM analysis (faster)
python main.py predict --home "Japan" --away "Morocco" --no-llm

# Save the result to a file
python main.py predict --home "Argentina" --away "Brazil" -o result.json
```

### Evaluate accuracy

```bash
python main.py evaluate --sample-size 500
```

### 2026 World Cup prediction

```bash
python main.py world-cup
```

### View Elo rankings

```bash
python main.py rankings --top 20
```

## 📝 Example Prediction Output

```
==================================================
  ⚽ Match Prediction: Brazil vs Germany
==================================================
  📊 Predicted probabilities:
     Brazil win:  56.1%
     Draw:        23.7%
     Germany win: 20.2%

  🏆 Predicted outcome: Home win (high confidence)

  ⚽ Expected score: 1.8 - 0.9
  📊 Expected total goals: 2.7

  📈 Elo ratings:
     Brazil:  1856.0
     Germany: 1723.0
     Difference: 133.0

  🔑 Key factors:
     • Brazil has a clear Elo advantage (difference: 133)
     • Most models agree on this prediction
     • High prediction confidence (top probability: 56.1%)
==================================================
```

## 🧪 Tests

```bash
python -m pytest tests/ -v
```

25 test cases covering: utility functions, Elo ratings, Poisson model, feature engineering, ML predictor, ensemble model, model save/load.

## 🔧 Configuration

LLM configuration lives in `.claude/settings.json`:

```json
{
  "env": {
    "ANTHROPIC_AUTH_TOKEN": "your-api-key",
    "ANTHROPIC_BASE_URL": "https://open.bigmodel.cn/api/anthropic",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "glm-5"
  }
}
```

Model hyperparameters can be tuned in `src/utils/config.py`.

## 📚 References

- [World Football Elo Ratings](https://www.eloratings.net/) — Elo rating algorithm
- [Dixon-Coles Model](https://dashee87.github.io/football/python/predicting-football-results-with-statistical-modelling-dixon-coles/) — Poisson regression extension
- [FiveThirtyEight SPI](https://fivethirtyeight.com/methodology-world-cup-forecast/) — World Cup forecast methodology
- [Kaggle International Football Results](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017) — Historical data source
- [ML for Soccer Prediction (2024)](https://arxiv.org/pdf/2403.07669) — Survey of ML for soccer prediction

## 📄 License

MIT
