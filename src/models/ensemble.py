"""
Ensemble prediction model combining Elo, Poisson, and ML models.

Implements a weighted ensemble that combines predictions from multiple
models to achieve higher accuracy than any individual model.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.features.feature_builder import FeatureBuilder
from src.models.elo import EloRatingSystem
from src.models.ml_predictor import MLPredictor
from src.models.poisson import PoissonGoalModel
from src.utils.config import get_config
from src.utils.helpers import normalize_probabilities, outcome_from_score

logger = logging.getLogger(__name__)


class EnsemblePredictor:
    """
    Ensemble predictor combining multiple prediction models.

    Combines:
    1. Elo rating system (baseline team strength)
    2. Poisson goal model (goal distribution modeling)
    3. XGBoost classifier (non-linear feature interactions)
    4. LightGBM classifier (gradient boosting with different bias)

    The ensemble uses calibrated weights based on validation performance.
    """

    def __init__(
        self,
        elo: Optional[EloRatingSystem] = None,
        poisson: Optional[PoissonGoalModel] = None,
        ml_predictor: Optional[MLPredictor] = None,
        feature_builder: Optional[FeatureBuilder] = None,
    ):
        self.config = get_config()
        self.elo = elo or EloRatingSystem()
        self.poisson = poisson or PoissonGoalModel()
        self.ml = ml_predictor or MLPredictor()
        self.feature_builder = feature_builder or FeatureBuilder(
            elo_system=self.elo,
            poisson_model=self.poisson,
        )
        self.weights = self.config.model.ensemble_weights.copy()
        # Decision strategy configuration
        self._decision_strategy = self.config.decision_strategy
        self._draw_threshold = self.config.draw_threshold
        self._draw_closeness_margin = self.config.draw_closeness_margin
        self._draw_boost_factor = self.config.draw_boost_factor
        self._is_trained = False
        self._validation_accuracy: float = 0.0

    def train(
        self,
        matches: pd.DataFrame,
        validation_ratio: float = 0.2,
    ) -> dict:
        """
        Train all sub-models and the ensemble.

        Args:
            matches: DataFrame with historical match results
            validation_ratio: Fraction of data for validation

        Returns:
            Dict with training and validation metrics
        """
        logger.info(f"Training ensemble on {len(matches)} matches...")

        # Split into train and validation by time
        split_idx = int(len(matches) * (1 - validation_ratio))
        train_matches = matches.iloc[:split_idx].copy()
        val_matches = matches.iloc[split_idx:].copy()

        logger.info(f"Train: {len(train_matches)}, Validation: {len(val_matches)}")

        # Step 1: Build Elo ratings from training data
        logger.info("Step 1/4: Building Elo ratings...")
        self.elo.build_ratings_from_history(train_matches)

        # Step 2: Fit Poisson model on training data
        logger.info("Step 2/4: Fitting Poisson model...")
        self.poisson.fit(train_matches)

        # Step 3: Build features and train ML models
        logger.info("Step 3/4: Building features and training ML models...")
        self.feature_builder = FeatureBuilder(
            elo_system=self.elo,
            poisson_model=self.poisson,
        )

        train_features = self.feature_builder.build_features(train_matches, is_training=True)
        feature_cols = self.feature_builder.get_feature_columns(train_features)

        ml_metrics = self.ml.train(train_features, feature_cols)

        # Step 4: Evaluate and optimize ensemble on validation set
        # Build features for validation set using training-period team stats
        logger.info("Step 4/4: Evaluating and optimizing ensemble weights...")
        all_features = self.feature_builder.build_features(
            pd.concat([train_matches, val_matches]), is_training=True
        )
        val_feature_start = len(train_matches)
        val_features = all_features.iloc[val_feature_start:].copy()

        # Optimize weights on validation features
        self._optimize_weights_on_features(val_features, val_matches)

        # Re-evaluate with optimized weights to get final metrics
        val_metrics = self._evaluate_on_features(val_features, val_matches)

        # Final retrain on all data for production use
        logger.info("Retraining on full dataset for production...")
        self.elo.build_ratings_from_history(matches)
        self.poisson.fit(matches)
        self.feature_builder = FeatureBuilder(
            elo_system=self.elo,
            poisson_model=self.poisson,
        )
        full_features = self.feature_builder.build_features(matches, is_training=True)
        feature_cols_full = self.feature_builder.get_feature_columns(full_features)
        self.ml.train(full_features, feature_cols_full)

        self._is_trained = True
        self._validation_accuracy = val_metrics.get("accuracy", 0.0)

        logger.info(f"Ensemble training complete. Validation accuracy: {self._validation_accuracy:.4f}")

        return {
            "ml_metrics": ml_metrics,
            "validation_metrics": val_metrics,
            "ensemble_weights": self.weights,
        }

    def predict(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = False,
        tournament: str = "Friendly",
    ) -> dict:
        """
        Predict match outcome using the ensemble.

        Args:
            home_team: Name of the home team
            away_team: Name of the away team
            neutral: Whether the match is at a neutral venue
            tournament: Tournament name

        Returns:
            Dict with:
                - probabilities: outcome probabilities
                - predicted_outcome: most likely outcome
                - confidence: confidence level
                - model_probabilities: individual model predictions
        """
        if not self._is_trained:
            raise RuntimeError("Ensemble not trained. Call train() first.")

        ensemble_probs, model_probs = self._compute_probabilities(
            home_team, away_team, neutral, tournament
        )

        # For neutral matches, symmetrize: the home/away ordering is arbitrary,
        # so average the prediction with the swapped-ordering prediction. This
        # removes ordering bias and improves away-win recall on neutral matches.
        if neutral:
            swapped_probs, _ = self._compute_probabilities(
                away_team, home_team, neutral, tournament
            )
            ensemble_probs = normalize_probabilities({
                "home_win": (ensemble_probs["home_win"] + swapped_probs["away_win"]) / 2,
                "draw": (ensemble_probs["draw"] + swapped_probs["draw"]) / 2,
                "away_win": (ensemble_probs["away_win"] + swapped_probs["home_win"]) / 2,
            })

        # Determine predicted outcome using the configured decision strategy
        predicted_outcome = self._decide_outcome(ensemble_probs)
        confidence = ensemble_probs[predicted_outcome]

        return {
            "probabilities": ensemble_probs,
            "predicted_outcome": predicted_outcome,
            "confidence": confidence,
            "model_probabilities": model_probs,
            "decision_strategy": self._decision_strategy,
        }

    def _compute_probabilities(
        self,
        home_team: str,
        away_team: str,
        neutral: bool,
        tournament: str,
    ) -> tuple[dict, dict]:
        """Compute per-model and combined probabilities for one ordering."""
        model_probs = {}

        # Elo prediction
        elo_probs = self.elo.predict_outcome(home_team, away_team, neutral)
        model_probs["elo"] = elo_probs

        # Poisson prediction
        poisson_probs = self.poisson.predict_outcome(home_team, away_team, neutral)
        model_probs["poisson"] = poisson_probs

        # ML prediction
        try:
            feat = self._build_prediction_features(
                home_team, away_team, neutral, tournament
            )
            ml_probs = self.ml.predict_single(feat)
            model_probs["xgboost"] = ml_probs  # ML predictor averages XGB and LGBM
        except Exception as e:
            logger.warning(f"ML prediction failed: {e}. Using fallback.")
            model_probs["xgboost"] = elo_probs  # Fallback to Elo

        ensemble_probs = self._combine_predictions(model_probs)
        return ensemble_probs, model_probs


    def _decide_outcome(self, probs: dict[str, float]) -> str:
        """
        Convert outcome probabilities to a single predicted outcome.

        Supports configurable decision strategies (see AppConfig.decision_strategy):
          - "argmax":     pick the highest-probability outcome (robust default)
          - "draw_aware": boost draw prediction for high-draw-rate tournaments

        The draw_aware strategy helps when a tournament has an abnormally high draw
        rate (e.g. cautious World Cup group-stage matches), but it slightly reduces
        accuracy on normal-draw-rate data — choose based on the expected draw rate.
        """
        strategy = self._decision_strategy

        if strategy == "draw_aware":
            # Only predict draw when it is genuinely competitive — i.e. the draw
            # probability clears the threshold AND no single win outcome strongly
            # dominates. This avoids wrongly predicting draw when one team is a
            # clear favourite (e.g. 64% home win, 21% draw).
            max_win = max(probs["home_win"], probs["away_win"])
            if (probs["draw"] >= self._draw_threshold
                    and probs["draw"] >= 0.5 * max_win):
                return "draw"
            # Closeness: when the top two outcomes are nearly tied, prefer draw
            sorted_vals = sorted(probs.values(), reverse=True)
            if (sorted_vals[0] - sorted_vals[1] < self._draw_closeness_margin
                    and probs["draw"] >= self._draw_threshold
                    and probs["draw"] >= 0.5 * max_win):
                return "draw"
            return max(probs, key=probs.get)

        # Default: argmax
        return max(probs, key=probs.get)

    def predict_with_analysis(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = False,
        tournament: str = "FIFA World Cup",
    ) -> dict:
        """
        Predict match outcome with detailed analysis.

        Returns prediction with additional context including
        expected goals, key factors, and model agreement.
        """
        result = self.predict(home_team, away_team, neutral, tournament)

        # Add expected goals from Poisson model
        if self.poisson._is_fitted:
            expected_goals = self.poisson.get_expected_goals(home_team, away_team, neutral)
            result["expected_goals"] = expected_goals

            # Most likely scorelines
            score_probs = self.poisson.predict_score_probabilities(home_team, away_team, neutral)
            top_scores = sorted(score_probs.items(), key=lambda x: x[1], reverse=True)[:5]
            result["likely_scores"] = [
                {"score": f"{s[0]}-{s[1]}", "probability": round(p, 3)}
                for (s, _), p in zip(top_scores, [x[1] for x in top_scores])
            ]

        # Model agreement analysis
        result["model_agreement"] = self._analyze_model_agreement(result["model_probabilities"])

        # Elo rating context
        result["elo_ratings"] = {
            home_team: round(self.elo.get_rating(home_team), 1),
            away_team: round(self.elo.get_rating(away_team), 1),
            "difference": round(self.elo.get_rating(home_team) - self.elo.get_rating(away_team), 1),
        }

        # Key factors
        result["key_factors"] = self._identify_key_factors(
            home_team, away_team, result
        )

        return result

    def _combine_predictions(
        self,
        model_probs: dict[str, dict[str, float]],
    ) -> dict[str, float]:
        """Combine model predictions using weighted averaging."""
        combined = {"home_win": 0.0, "draw": 0.0, "away_win": 0.0}

        # Map model names to weights
        weight_map = {
            "elo": self.weights.get("elo", 0.15),
            "poisson": self.weights.get("poisson", 0.25),
            "xgboost": self.weights.get("xgboost", 0.35) + self.weights.get("lightgbm", 0.25),
        }

        total_weight = 0.0
        for model_name, probs in model_probs.items():
            weight = weight_map.get(model_name, 0.1)
            for outcome in combined:
                combined[outcome] += probs.get(outcome, 0.0) * weight
            total_weight += weight

        # Normalize
        if total_weight > 0:
            combined = {k: v / total_weight for k, v in combined.items()}

        return normalize_probabilities(combined)

    def _evaluate_ensemble(self, val_matches: pd.DataFrame) -> dict:
        """Evaluate ensemble on validation matches."""
        correct = 0
        total = 0
        rps_scores = []

        from src.utils.helpers import calculate_rps

        for _, row in val_matches.iterrows():
            try:
                result = self.predict(
                    row["home_team"],
                    row["away_team"],
                    row.get("neutral", True),
                    row.get("tournament", "Friendly"),
                )

                actual = row["outcome"]
                predicted = result["predicted_outcome"]

                if predicted == actual:
                    correct += 1
                total += 1

                rps = calculate_rps(result["probabilities"], actual)
                rps_scores.append(rps)

            except Exception as e:
                logger.debug(f"Prediction failed for {row['home_team']} vs {row['away_team']}: {e}")
                continue

        accuracy = correct / total if total > 0 else 0.0
        avg_rps = np.mean(rps_scores) if rps_scores else 1.0

        return {
            "accuracy": accuracy,
            "total_matches": total,
            "correct_predictions": correct,
            "avg_rps": avg_rps,
        }

    def _evaluate_on_features(self, val_features: pd.DataFrame, val_matches: pd.DataFrame) -> dict:
        """Evaluate ensemble using pre-built feature DataFrame."""
        correct = 0
        total = 0
        rps_scores = []

        from src.utils.helpers import calculate_rps

        feature_cols = self.ml._feature_columns
        X_val = val_features[feature_cols].fillna(0).replace([np.inf, -np.inf], 0) if feature_cols else None

        # Pre-compute all ML predictions at once for efficiency
        ml_all_probs = None
        if X_val is not None and self.ml._is_trained:
            try:
                ml_all_probs = self.ml.predict(val_features)
            except Exception:
                pass

        for i, (_, row) in enumerate(val_matches.iterrows()):
            try:
                home_team = row["home_team"]
                away_team = row["away_team"]
                neutral = row.get("neutral", True)
                actual = row["outcome"]

                # Get Elo prediction
                elo_probs = self.elo.predict_outcome(home_team, away_team, neutral)

                # Get Poisson prediction
                poisson_probs = self.poisson.predict_outcome(home_team, away_team, neutral)

                # Get ML prediction (use pre-computed batch predictions)
                match_key = f"{home_team}_vs_{away_team}"
                ml_probs = ml_all_probs.get(match_key, ml_all_probs.get(f"match_{i}", None)) if ml_all_probs else None
                if ml_probs is None:
                    # Fallback to individual prediction
                    if X_val is not None and i < len(X_val):
                        try:
                            ml_probs = self.ml.predict_single(
                                val_features.iloc[i][feature_cols].to_dict()
                            )
                        except Exception:
                            ml_probs = {"home_win": 0.33, "draw": 0.33, "away_win": 0.33}
                    else:
                        ml_probs = {"home_win": 0.33, "draw": 0.33, "away_win": 0.33}

                # Combine with current weights
                model_probs = {
                    "elo": elo_probs,
                    "poisson": poisson_probs,
                    "xgboost": ml_probs,
                }
                combined = self._combine_predictions(model_probs)
                predicted = max(combined, key=combined.get)

                if predicted == actual:
                    correct += 1
                total += 1

                rps = calculate_rps(combined, actual)
                rps_scores.append(rps)

            except Exception as e:
                logger.debug(f"Feature evaluation failed: {e}")
                continue

        accuracy = correct / total if total > 0 else 0.0
        avg_rps = np.mean(rps_scores) if rps_scores else 1.0

        return {
            "accuracy": accuracy,
            "total_matches": total,
            "correct_predictions": correct,
            "avg_rps": avg_rps,
        }

    def _optimize_weights_on_features(self, val_features: pd.DataFrame, val_matches: pd.DataFrame) -> None:
        """Optimize ensemble weights using pre-built features."""
        best_accuracy = 0.0
        best_weights = self.weights.copy()

        # Weight grid — Poisson is the strongest single model, so include
        # Poisson-heavy options. ML adds value once features are built correctly.
        weight_options = [
            # Poisson-dominant (Poisson is the best single model ~61.6%)
            {"elo": 0.10, "poisson": 0.50, "xgboost": 0.25, "lightgbm": 0.15},
            {"elo": 0.10, "poisson": 0.55, "xgboost": 0.20, "lightgbm": 0.15},
            {"elo": 0.15, "poisson": 0.50, "xgboost": 0.20, "lightgbm": 0.15},
            {"elo": 0.20, "poisson": 0.45, "xgboost": 0.20, "lightgbm": 0.15},
            {"elo": 0.05, "poisson": 0.55, "xgboost": 0.25, "lightgbm": 0.15},
            {"elo": 0.10, "poisson": 0.45, "xgboost": 0.30, "lightgbm": 0.15},
            {"elo": 0.15, "poisson": 0.40, "xgboost": 0.30, "lightgbm": 0.15},
            # Balanced
            {"elo": 0.15, "poisson": 0.35, "xgboost": 0.30, "lightgbm": 0.20},
            {"elo": 0.20, "poisson": 0.30, "xgboost": 0.30, "lightgbm": 0.20},
            {"elo": 0.10, "poisson": 0.30, "xgboost": 0.35, "lightgbm": 0.25},
            # ML-heavier
            {"elo": 0.10, "poisson": 0.25, "xgboost": 0.40, "lightgbm": 0.25},
            {"elo": 0.05, "poisson": 0.20, "xgboost": 0.45, "lightgbm": 0.30},
        ]

        for weights in weight_options:
            self.weights = weights
            metrics = self._evaluate_on_features(val_features, val_matches)
            acc = metrics.get("accuracy", 0.0)
            if acc > best_accuracy:
                best_accuracy = acc
                best_weights = weights.copy()

        self.weights = best_weights
        logger.info(f"Optimized weights: {best_weights} (accuracy: {best_accuracy:.4f})")

    def _optimize_weights(self, val_matches: pd.DataFrame) -> None:
        """Optimize ensemble weights using grid search on validation data."""
        best_accuracy = 0.0
        best_weights = self.weights.copy()

        # Simple grid search over weight combinations
        weight_options = [
            {"elo": 0.10, "poisson": 0.20, "xgboost": 0.40, "lightgbm": 0.30},
            {"elo": 0.15, "poisson": 0.25, "xgboost": 0.35, "lightgbm": 0.25},
            {"elo": 0.20, "poisson": 0.20, "xgboost": 0.35, "lightgbm": 0.25},
            {"elo": 0.10, "poisson": 0.30, "xgboost": 0.35, "lightgbm": 0.25},
            {"elo": 0.15, "poisson": 0.20, "xgboost": 0.40, "lightgbm": 0.25},
            {"elo": 0.15, "poisson": 0.25, "xgboost": 0.30, "lightgbm": 0.30},
        ]

        for weights in weight_options:
            self.weights = weights
            correct = 0
            total = 0

            for _, row in val_matches.iterrows():
                try:
                    result = self.predict(
                        row["home_team"],
                        row["away_team"],
                        row.get("neutral", True),
                        row.get("tournament", "Friendly"),
                    )
                    if result["predicted_outcome"] == row["outcome"]:
                        correct += 1
                    total += 1
                except Exception:
                    continue

            acc = correct / total if total > 0 else 0.0
            if acc > best_accuracy:
                best_accuracy = acc
                best_weights = weights.copy()

        self.weights = best_weights
        logger.info(f"Optimized weights: {best_weights} (accuracy: {best_accuracy:.4f})")

    def _build_prediction_features(
        self,
        home_team: str,
        away_team: str,
        neutral: bool,
        tournament: str,
    ) -> dict[str, float]:
        """Build feature dict for a single match prediction using the full feature builder."""
        # Use the FeatureBuilder to generate all features including form, H2H, etc.
        features = self.feature_builder.build_single_match_features(
            home_team=home_team,
            away_team=away_team,
            neutral=neutral,
            tournament=tournament,
            feature_columns=self.ml._feature_columns,
        )

        # Ensure all ML feature columns are present
        for col in self.ml._feature_columns:
            if col not in features:
                features[col] = 0.0

        return features

    def _analyze_model_agreement(self, model_probs: dict) -> dict:
        """Analyze agreement between models."""
        outcomes = ["home_win", "draw", "away_win"]

        # Check if all models agree on the most likely outcome
        top_outcomes = []
        for model_name, probs in model_probs.items():
            top = max(probs, key=probs.get)
            top_outcomes.append(top)

        agreement_count = max(top_outcomes.count(o) for o in set(top_outcomes))
        total_models = len(model_probs)
        agreement_rate = agreement_count / total_models if total_models > 0 else 0

        return {
            "all_agree": agreement_count == total_models,
            "agreement_rate": agreement_rate,
            "majority_outcome": max(set(top_outcomes), key=top_outcomes.count),
            "disagreeing_models": [
                name for name, probs in model_probs.items()
                if max(probs, key=probs.get) != max(set(top_outcomes), key=top_outcomes.count)
            ],
        }

    def _identify_key_factors(
        self,
        home_team: str,
        away_team: str,
        result: dict,
    ) -> list[str]:
        """Identify key factors influencing the prediction."""
        factors = []

        # Elo rating difference
        elo_diff = result.get("elo_ratings", {}).get("difference", 0)
        if abs(elo_diff) > 100:
            stronger = home_team if elo_diff > 0 else away_team
            factors.append(f"{stronger}队在Elo评分上有明显优势（差值: {abs(elo_diff):.0f}）")
        elif abs(elo_diff) > 50:
            stronger = home_team if elo_diff > 0 else away_team
            factors.append(f"{stronger}队在Elo评分上有一定优势（差值: {abs(elo_diff):.0f}）")

        # Expected goals
        eg = result.get("expected_goals", {})
        if eg:
            total_xg = eg.get("total_expected_goals", 0)
            if total_xg > 3.0:
                factors.append(f"预计将是一场高比分比赛（预期总进球: {total_xg:.1f}）")
            elif total_xg < 2.0:
                factors.append(f"预计将是一场低比分比赛（预期总进球: {total_xg:.1f}）")

        # Model agreement
        agreement = result.get("model_agreement", {})
        if agreement.get("all_agree"):
            factors.append("所有模型一致认同该预测结果")
        elif agreement.get("agreement_rate", 0) >= 0.67:
            factors.append("多数模型认同该预测结果")

        # Probability magnitude
        probs = result.get("probabilities", {})
        max_prob = max(probs.values())
        if max_prob > 0.55:
            factors.append(f"预测信心较高（最高概率: {max_prob:.1%}）")
        elif max_prob < 0.42:
            factors.append("比赛结果高度不确定，各结果概率接近")

        return factors

    def save(self, directory: str) -> None:
        """Save the entire ensemble model."""
        import json
        import os

        os.makedirs(directory, exist_ok=True)

        # Save Elo ratings
        elo_path = os.path.join(directory, "elo_ratings.json")
        self.elo.save_ratings(elo_path)

        # Save Poisson model parameters
        poisson_path = os.path.join(directory, "poisson_model.json")
        poisson_data = {
            "team_attack": self.poisson.team_attack,
            "team_defense": self.poisson.team_defense,
            "home_advantage": self.poisson.home_advantage,
            "rho": self.poisson.rho,
            "avg_home_goals": self.poisson._avg_home_goals,
            "avg_away_goals": self.poisson._avg_away_goals,
            "is_fitted": self.poisson._is_fitted,
        }
        with open(poisson_path, "w", encoding="utf-8") as f:
            json.dump(poisson_data, f, indent=2, ensure_ascii=False)

        # Save ML models
        ml_dir = os.path.join(directory, "ml_models")
        self.ml.save_models(ml_dir)

        # Save ensemble metadata
        meta = {
            "weights": self.weights,
            "is_trained": self._is_trained,
            "validation_accuracy": self._validation_accuracy,
            "decision_strategy": self._decision_strategy,
            "draw_threshold": self._draw_threshold,
            "draw_closeness_margin": self._draw_closeness_margin,
            "draw_boost_factor": self._draw_boost_factor,
        }
        meta_path = os.path.join(directory, "ensemble_meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        logger.info(f"Ensemble model saved to {directory}")

    def load(self, directory: str) -> None:
        """Load the entire ensemble model."""
        import json
        import os

        # Load Elo ratings
        elo_path = os.path.join(directory, "elo_ratings.json")
        if os.path.exists(elo_path):
            self.elo.load_ratings(elo_path)

        # Load Poisson model parameters
        poisson_path = os.path.join(directory, "poisson_model.json")
        if os.path.exists(poisson_path):
            with open(poisson_path, "r", encoding="utf-8") as f:
                pdata = json.load(f)
            self.poisson.team_attack = pdata.get("team_attack", {})
            self.poisson.team_defense = pdata.get("team_defense", {})
            self.poisson.home_advantage = pdata.get("home_advantage", 1.0)
            self.poisson.rho = pdata.get("rho", self.poisson.config.rho)
            self.poisson._avg_home_goals = pdata.get("avg_home_goals", self.poisson.config.base_home_goals)
            self.poisson._avg_away_goals = pdata.get("avg_away_goals", self.poisson.config.base_away_goals)
            self.poisson._is_fitted = pdata.get("is_fitted", False)

        # Load ML models
        ml_dir = os.path.join(directory, "ml_models")
        if os.path.exists(ml_dir):
            self.ml.load_models(ml_dir)

        # Load ensemble metadata
        meta_path = os.path.join(directory, "ensemble_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
            self.weights = meta.get("weights", self.weights)
            self._is_trained = meta.get("is_trained", False)
            self._validation_accuracy = meta.get("validation_accuracy", 0.0)
            self._decision_strategy = meta.get("decision_strategy", self._decision_strategy)
            self._draw_threshold = meta.get("draw_threshold", self._draw_threshold)
            self._draw_closeness_margin = meta.get("draw_closeness_margin", self._draw_closeness_margin)
            self._draw_boost_factor = meta.get("draw_boost_factor", self._draw_boost_factor)

        # Update feature builder
        self.feature_builder = FeatureBuilder(
            elo_system=self.elo,
            poisson_model=self.poisson,
        )

        logger.info(f"Ensemble model loaded from {directory}")
