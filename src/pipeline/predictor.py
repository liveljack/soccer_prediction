"""
Prediction pipeline orchestrating data collection, model training,
and match prediction.
"""

import json
import logging
import os
from datetime import datetime
from typing import Optional

import pandas as pd

from src.analysis.llm_analyzer import LLMAnalyzer
from src.data.collector import DataCollector
from src.features.feature_builder import FeatureBuilder
from src.models.elo import EloRatingSystem
from src.models.ensemble import EnsemblePredictor
from src.models.ml_predictor import MLPredictor
from src.models.poisson import PoissonGoalModel
from src.utils.config import get_config
from src.utils.helpers import (
    confidence_level,
    format_prediction_summary,
    outcome_to_label,
)

logger = logging.getLogger(__name__)


class PredictionPipeline:
    """
    End-to-end prediction pipeline.

    Orchestrates:
    1. Data collection and caching
    2. Model training (Elo, Poisson, ML, Ensemble)
    3. Match prediction with analysis
    4. LLM-powered explanation generation
    """

    def __init__(self):
        self.config = get_config()
        self.collector = DataCollector(self.config.data)
        self.elo = EloRatingSystem(self.config.elo)
        self.poisson = PoissonGoalModel(self.config.poisson)
        self.ml = MLPredictor(self.config.model)
        self.feature_builder = FeatureBuilder(self.elo, self.poisson)
        self.ensemble = EnsemblePredictor(
            elo=self.elo,
            poisson=self.poisson,
            ml_predictor=self.ml,
            feature_builder=self.feature_builder,
        )
        self.llm_analyzer = LLMAnalyzer(self.config.llm)
        self._is_initialized = False

    def initialize(self, force_download: bool = False) -> None:
        """
        Initialize the pipeline by loading data and models.

        Args:
            force_download: Force re-download of data
        """
        logger.info("Initializing prediction pipeline...")

        # Load data
        self.matches = self.collector.load_results(refresh=force_download)
        logger.info(f"Loaded {len(self.matches)} matches")

        # Filter to relevant time period (last 10 years)
        cutoff_year = datetime.now().year - self.config.data.max_history_years
        self.matches = self.matches[self.matches["year"] >= cutoff_year]
        logger.info(f"Using {len(self.matches)} matches from {cutoff_year} onwards")

        self._is_initialized = True
        logger.info("Pipeline initialized successfully")

    def train_models(self, validation_ratio: float = 0.2) -> dict:
        """
        Train all prediction models.

        Args:
            validation_ratio: Fraction of data for validation

        Returns:
            Dict with training metrics
        """
        if not self._is_initialized:
            self.initialize()

        logger.info("Training prediction models...")
        metrics = self.ensemble.train(self.matches, validation_ratio)

        # After training, rebuild feature builder with full data for prediction
        # This ensures team_stats include all historical matches
        self.ensemble.feature_builder.init_team_stats_from_matches(self.matches)

        # Save trained models
        models_dir = self.config.data.trained_models_dir
        os.makedirs(models_dir, exist_ok=True)
        self.ensemble.save(models_dir)

        logger.info(f"Model training complete. Validation accuracy: {metrics.get('validation_metrics', {}).get('accuracy', 0):.4f}")
        return metrics

    def set_decision_strategy(self, strategy: str = "argmax") -> None:
        """
        Set the decision strategy for converting probabilities to outcomes.

        Args:
            strategy: "argmax" (robust default) or "draw_aware"
                      (boosts draw prediction for high-draw-rate tournaments)
        """
        self.ensemble._decision_strategy = strategy
        logger.info(f"Decision strategy set to: {strategy}")

    def load_trained_models(self) -> bool:
        """
        Load previously trained models.

        Returns:
            True if models loaded successfully
        """
        models_dir = self.config.data.trained_models_dir
        if not os.path.exists(models_dir):
            logger.warning(f"No trained models found at {models_dir}")
            return False

        try:
            self.ensemble.load(models_dir)
            logger.info("Loaded trained models successfully")
            return True
        except Exception as e:
            logger.warning(f"Failed to load models: {e}")
            return False

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = True,
        tournament: str = "FIFA World Cup",
        use_llm: bool = True,
    ) -> dict:
        """
        Predict a single match outcome.

        Args:
            home_team: Name of the home team
            away_team: Name of the away team
            neutral: Whether the match is at a neutral venue
            tournament: Tournament name
            use_llm: Whether to generate LLM analysis

        Returns:
            Complete prediction result with analysis
        """
        if not self.ensemble._is_trained:
            if not self.load_trained_models():
                logger.info("No trained models found. Training new models...")
                self.train_models()

        # Get ensemble prediction with detailed analysis
        result = self.ensemble.predict_with_analysis(
            home_team, away_team, neutral, tournament
        )

        # Add match metadata
        result["home_team"] = home_team
        result["away_team"] = away_team
        result["tournament"] = tournament
        result["neutral"] = neutral
        result["prediction_time"] = datetime.now().isoformat()

        # Generate LLM analysis
        if use_llm:
            try:
                analysis = self.llm_analyzer.generate_match_preview(
                    home_team, away_team, result, tournament
                )
                result["llm_analysis"] = analysis
            except Exception as e:
                logger.warning(f"LLM analysis generation failed: {e}")
                result["llm_analysis"] = self.llm_analyzer._template_analysis(
                    home_team, away_team, result, "zh"
                )

        return result

    def predict_tournament_matches(
        self,
        matches: list[dict],
        use_llm: bool = False,
    ) -> list[dict]:
        """
        Predict multiple matches (e.g., tournament fixtures).

        Args:
            matches: List of dicts with 'home_team', 'away_team', 'neutral', 'tournament'
            use_llm: Whether to generate LLM analysis for each match

        Returns:
            List of prediction results
        """
        results = []
        for match in matches:
            try:
                result = self.predict_match(
                    home_team=match["home_team"],
                    away_team=match["away_team"],
                    neutral=match.get("neutral", True),
                    tournament=match.get("tournament", "FIFA World Cup"),
                    use_llm=use_llm,
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Prediction failed for {match}: {e}")

        return results

    def evaluate_accuracy(
        self,
        test_matches: Optional[pd.DataFrame] = None,
        sample_size: int = 200,
    ) -> dict:
        """
        Evaluate prediction accuracy on test data.

        Args:
            test_matches: Optional test DataFrame. If None, uses recent matches.
            sample_size: Number of matches to evaluate

        Returns:
            Dict with accuracy metrics
        """
        if not self.ensemble._is_trained:
            self.load_trained_models()

        if test_matches is None:
            if not self._is_initialized:
                self.initialize()
            # Use most recent matches as test set
            test_matches = self.matches.tail(sample_size)

        from src.utils.helpers import calculate_rps

        correct = 0
        total = 0
        rps_scores = []
        outcome_correct = {"home_win": 0, "draw": 0, "away_win": 0}
        outcome_total = {"home_win": 0, "draw": 0, "away_win": 0}

        for _, row in test_matches.iterrows():
            try:
                result = self.ensemble.predict(
                    row["home_team"],
                    row["away_team"],
                    row.get("neutral", True),
                    row.get("tournament", "Friendly"),
                )

                actual = row["outcome"]
                predicted = result["predicted_outcome"]

                outcome_total[actual] = outcome_total.get(actual, 0) + 1
                if predicted == actual:
                    correct += 1
                    outcome_correct[actual] = outcome_correct.get(actual, 0) + 1

                total += 1
                rps = calculate_rps(result["probabilities"], actual)
                rps_scores.append(rps)

            except Exception as e:
                logger.debug(f"Evaluation failed: {e}")
                continue

        accuracy = correct / total if total > 0 else 0.0
        avg_rps = sum(rps_scores) / len(rps_scores) if rps_scores else 1.0

        # Per-outcome accuracy
        outcome_accuracy = {}
        for outcome in ["home_win", "draw", "away_win"]:
            if outcome_total.get(outcome, 0) > 0:
                outcome_accuracy[outcome] = outcome_correct.get(outcome, 0) / outcome_total[outcome]

        # Competitive matches only accuracy (excluding friendlies)
        competitive_metrics = self._evaluate_competitive_only(test_matches)

        metrics = {
            "overall_accuracy": accuracy,
            "total_matches": total,
            "correct_predictions": correct,
            "avg_rps": avg_rps,
            "outcome_accuracy": outcome_accuracy,
            "competitive_accuracy": competitive_metrics.get("accuracy", 0.0),
            "competitive_total": competitive_metrics.get("total", 0),
            "competitive_correct": competitive_metrics.get("correct", 0),
            "meets_target": competitive_metrics.get("accuracy", 0.0) >= self.config.target_accuracy,
        }

        logger.info(f"Accuracy evaluation: {accuracy:.4f} ({correct}/{total})")
        logger.info(f"Competitive matches: {competitive_metrics.get('accuracy', 0):.4f} ({competitive_metrics.get('correct', 0)}/{competitive_metrics.get('total', 0)})")
        logger.info(f"Target met: {metrics['meets_target']} (target: {self.config.target_accuracy:.0%})")

        return metrics

    def _evaluate_competitive_only(self, test_matches: pd.DataFrame) -> dict:
        """Evaluate accuracy on competitive (non-friendly) matches only."""
        competitive = test_matches[~test_matches.get("is_friendly", False)]
        if len(competitive) == 0:
            return {"accuracy": 0.0, "total": 0, "correct": 0}

        from src.utils.helpers import calculate_rps

        correct = 0
        total = 0

        for _, row in competitive.iterrows():
            try:
                result = self.ensemble.predict(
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

        return {
            "accuracy": correct / total if total > 0 else 0.0,
            "total": total,
            "correct": correct,
        }

    def get_world_cup_2026_predictions(self) -> list[dict]:
        """
        Generate predictions for the 2026 FIFA World Cup.

        Returns predictions for likely group stage matchups.
        """
        # 2026 World Cup qualified/potential teams
        wc_teams = [
            # Already qualified / hosts
            "United States", "Canada", "Mexico",
            # Traditional powerhouses
            "Brazil", "Argentina", "France", "Germany", "Spain",
            "England", "Italy", "Netherlands", "Portugal", "Belgium",
            "Croatia", "Uruguay",
            # Other likely qualifiers
            "Japan", "South Korea", "Australia", "Iran",
            "Saudi Arabia", "Morocco", "Senegal", "Nigeria",
            "Ghana", "Cameroon", "Tunisia", "Egypt",
            "Colombia", "Chile", "Ecuador", "Peru",
            "Denmark", "Switzerland", "Austria", "Serbia",
            "Poland", "Sweden", "Ukraine", "Turkey",
        ]

        # Generate interesting matchups
        marquee_matches = [
            {"home_team": "Brazil", "away_team": "Germany", "neutral": True, "tournament": "FIFA World Cup"},
            {"home_team": "France", "away_team": "Argentina", "neutral": True, "tournament": "FIFA World Cup"},
            {"home_team": "England", "away_team": "Spain", "neutral": True, "tournament": "FIFA World Cup"},
            {"home_team": "United States", "away_team": "Mexico", "neutral": False, "tournament": "FIFA World Cup"},
            {"home_team": "Netherlands", "away_team": "Croatia", "neutral": True, "tournament": "FIFA World Cup"},
            {"home_team": "Portugal", "away_team": "Uruguay", "neutral": True, "tournament": "FIFA World Cup"},
            {"home_team": "Italy", "away_team": "Belgium", "neutral": True, "tournament": "FIFA World Cup"},
            {"home_team": "Japan", "away_team": "Morocco", "neutral": True, "tournament": "FIFA World Cup"},
            {"home_team": "Brazil", "away_team": "France", "neutral": True, "tournament": "FIFA World Cup"},
            {"home_team": "Argentina", "away_team": "England", "neutral": True, "tournament": "FIFA World Cup"},
            {"home_team": "Germany", "away_team": "Spain", "neutral": True, "tournament": "FIFA World Cup"},
            {"home_team": "United States", "away_team": "England", "neutral": True, "tournament": "FIFA World Cup"},
        ]

        results = []
        for match in marquee_matches:
            try:
                prediction = self.predict_match(
                    home_team=match["home_team"],
                    away_team=match["away_team"],
                    neutral=match["neutral"],
                    tournament=match["tournament"],
                    use_llm=False,  # Skip LLM for batch predictions
                )
                results.append(prediction)
            except Exception as e:
                logger.error(f"WC prediction failed: {e}")

        return results
