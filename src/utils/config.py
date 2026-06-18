"""Configuration management for the soccer prediction system."""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LLMConfig:
    """Configuration for LLM (GLM model) integration."""

    api_key: str = os.getenv("ANTHROPIC_AUTH_TOKEN", "")
    base_url: str = os.getenv(
        "ANTHROPIC_BASE_URL", "https://open.bigmodel.cn/api/anthropic"
    )
    model: str = os.getenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "glm-5.1")
    timeout_ms: int = int(os.getenv("API_TIMEOUT_MS", "3000000"))
    max_tokens: int = 4096
    temperature: float = 0.3


@dataclass
class EloConfig:
    """Configuration for Elo rating system."""

    initial_rating: float = 1500.0
    k_factor: float = 15.0  # Tuned K-factor for international football
    home_advantage: float = 50.0  # Tuned home field advantage in Elo points
    decay_rate: float = 0.03  # Time decay for older matches
    min_matches: int = 5  # Minimum matches before full K-factor


@dataclass
class PoissonConfig:
    """Configuration for Poisson goal model."""

    base_home_goals: float = 1.5  # Average home goals
    base_away_goals: float = 1.1  # Average away goals
    home_advantage_factor: float = 1.15  # Home scoring multiplier
    rho: float = -0.13  # Dixon-Coles adjustment parameter


@dataclass
class ModelConfig:
    """Configuration for ML models."""

    xgboost_params: dict = field(
        default_factory=lambda: {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.03,
            "subsample": 0.75,
            "colsample_bytree": 0.75,
            "min_child_weight": 3,
            "objective": "multi:softprob",
            "num_class": 3,
            "eval_metric": "mlogloss",
            "random_state": 42,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }
    )
    lgbm_params: dict = field(
        default_factory=lambda: {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.03,
            "subsample": 0.75,
            "colsample_bytree": 0.75,
            "min_child_samples": 15,
            "objective": "multiclass",
            "num_class": 3,
            "random_state": 42,
            "verbose": -1,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }
    )
    ensemble_weights: dict = field(
        default_factory=lambda: {
            "elo": 0.20,
            "poisson": 0.45,
            "xgboost": 0.20,
            "lightgbm": 0.15,
        }
    )


@dataclass
class DataConfig:
    """Configuration for data sources."""

    data_dir: str = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "temp", "data"
    )
    kaggle_results_url: str = (
        "https://raw.githubusercontent.com/martj42/"
        "international_results/master/results.csv"
    )
    kaggle_goalscorers_url: str = (
        "https://raw.githubusercontent.com/martj42/"
        "international_results/master/goalscorers.csv"
    )
    kaggle_shootouts_url: str = (
        "https://raw.githubusercontent.com/martj42/"
        "international_results/master/shootouts.csv"
    )
    historical_data_file: str = "results.csv"
    goalscorers_file: str = "goalscorers.csv"
    shootouts_file: str = "shootouts.csv"
    features_file: str = "match_features.csv"
    elo_ratings_file: str = "elo_ratings.json"
    trained_models_dir: str = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "temp",
        "trained_models",
    )
    max_history_years: int = 10  # Use last 10 years of data (2016+ for 2026)


@dataclass
class AppConfig:
    """Main application configuration."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    elo: EloConfig = field(default_factory=EloConfig)
    poisson: PoissonConfig = field(default_factory=PoissonConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    target_accuracy: float = 0.60
    confidence_threshold: float = 0.55  # Minimum probability to make a prediction
    test_split_ratio: float = 0.2
    validation_seasons: int = 2  # Use last N years for validation
    # Decision strategy for converting probabilities to a predicted outcome:
    #   "argmax"      — pick highest probability (default, robust on normal draw rates)
    #   "draw_aware"  — boost draw prediction for high-draw-rate tournaments (e.g. WC group stage)
    decision_strategy: str = "argmax"
    draw_threshold: float = 0.18  # draw_aware: predict draw if P(draw) >= threshold
    draw_closeness_margin: float = (
        0.12  # draw_aware: also predict draw if top-2 probs within this margin
    )
    draw_boost_factor: float = (
        1.0  # multiplicative boost on P(draw) before argmax (1.0 = no boost)
    )


# Global config singleton
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """Get the global application configuration."""
    global _config
    if _config is None:
        _config = AppConfig()
    return _config


def set_config(config: AppConfig) -> None:
    """Set the global application configuration."""
    global _config
    _config = config
