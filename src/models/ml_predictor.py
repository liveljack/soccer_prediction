"""
Machine Learning models for football match prediction.

Implements XGBoost and LightGBM classifiers for match outcome prediction,
with proper cross-validation and hyperparameter tuning.
"""

import logging
import os
import pickle
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.model_selection import TimeSeriesSplit

from src.utils.config import ModelConfig, get_config
from src.utils.helpers import normalize_probabilities

logger = logging.getLogger(__name__)

# Outcome encoding
OUTCOME_MAP = {"home_win": 0, "draw": 1, "away_win": 2}
OUTCOME_INVERSE = {v: k for k, v in OUTCOME_MAP.items()}


class MLPredictor:
    """ML-based match outcome predictor using gradient boosting models."""

    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or get_config().model
        self.xgb_model = None
        self.lgbm_model = None
        self._is_trained = False
        self._feature_columns: list[str] = []

    def _prepare_data(
        self,
        features_df: pd.DataFrame,
        feature_cols: Optional[list[str]] = None,
    ) -> tuple[pd.DataFrame, Optional[pd.Series]]:
        """Prepare feature matrix and target vector."""
        if feature_cols is None:
            feature_cols = self._feature_columns
            if not feature_cols:
                # Auto-detect feature columns
                exclude = {"match_date", "home_team", "away_team", "target"}
                feature_cols = [c for c in features_df.columns if c not in exclude]

        self._feature_columns = feature_cols
        X = features_df[feature_cols].copy()

        # Handle missing values
        X = X.fillna(0)

        # Handle infinite values
        X = X.replace([np.inf, -np.inf], 0)

        y = None
        if "target" in features_df.columns:
            y = features_df["target"].map(OUTCOME_MAP)

        return X, y

    def train(
        self,
        features_df: pd.DataFrame,
        feature_cols: Optional[list[str]] = None,
    ) -> dict:
        """
        Train XGBoost and LightGBM models on the feature data.

        Uses time-series cross-validation for evaluation.

        Args:
            features_df: DataFrame with features and target
            feature_cols: List of feature column names

        Returns:
            Dict with training metrics
        """
        try:
            import xgboost as xgb
        except ImportError:
            logger.warning("XGBoost not available. Install with: pip install xgboost")
            xgb = None

        try:
            import lightgbm as lgbm
        except ImportError:
            logger.warning("LightGBM not available. Install with: pip install lightgbm")
            lgbm = None

        X, y = self._prepare_data(features_df, feature_cols)

        if y is None:
            raise ValueError("Target variable 'target' not found in features DataFrame")

        # Drop rows with missing target
        mask = y.notna()
        X = X[mask]
        y = y[mask].astype(int)

        logger.info(f"Training ML models on {len(X)} samples with {len(X.columns)} features")

        metrics = {}

        # Time-series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        cv_accuracies_xgb = []
        cv_accuracies_lgbm = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            # Train XGBoost
            if xgb is not None:
                xgb_model = xgb.XGBClassifier(**self.config.xgboost_params)
                xgb_model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )
                y_pred_xgb = xgb_model.predict(X_val)
                acc_xgb = accuracy_score(y_val, y_pred_xgb)
                cv_accuracies_xgb.append(acc_xgb)

            # Train LightGBM
            if lgbm is not None:
                lgbm_model = lgbm.LGBMClassifier(**self.config.lgbm_params)
                lgbm_model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgbm.early_stopping(50, verbose=False), lgbm.log_evaluation(0)],
                )
                y_pred_lgbm = lgbm_model.predict(X_val)
                acc_lgbm = accuracy_score(y_val, y_pred_lgbm)
                cv_accuracies_lgbm.append(acc_lgbm)

        # Report CV scores
        if cv_accuracies_xgb:
            metrics["xgb_cv_accuracy"] = np.mean(cv_accuracies_xgb)
            logger.info(f"XGBoost CV accuracy: {metrics['xgb_cv_accuracy']:.4f}")
        if cv_accuracies_lgbm:
            metrics["lgbm_cv_accuracy"] = np.mean(cv_accuracies_lgbm)
            logger.info(f"LightGBM CV accuracy: {metrics['lgbm_cv_accuracy']:.4f}")

        # Train final models on all data
        if xgb is not None:
            self.xgb_model = xgb.XGBClassifier(**self.config.xgboost_params)
            self.xgb_model.fit(X, y, verbose=False)
            logger.info("XGBoost model trained on full dataset")

        if lgbm is not None:
            self.lgbm_model = lgbm.LGBMClassifier(**self.config.lgbm_params)
            self.lgbm_model.fit(X, y)
            logger.info("LightGBM model trained on full dataset")

        self._is_trained = True

        # Feature importance
        if self.xgb_model is not None:
            importance = pd.Series(
                self.xgb_model.feature_importances_,
                index=self._feature_columns,
            ).sort_values(ascending=False)
            logger.info(f"Top 10 features:\n{importance.head(10)}")
            metrics["feature_importance"] = importance.to_dict()

        return metrics

    def predict(
        self,
        features_df: pd.DataFrame,
    ) -> dict[str, dict[str, float]]:
        """
        Predict match outcomes.

        Args:
            features_df: DataFrame with match features

        Returns:
            Dict mapping match identifier to outcome probabilities
        """
        if not self._is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        X, _ = self._prepare_data(features_df)

        results = {}

        # XGBoost predictions
        if self.xgb_model is not None:
            xgb_proba = self.xgb_model.predict_proba(X)
        else:
            xgb_proba = None

        # LightGBM predictions
        if self.lgbm_model is not None:
            lgbm_proba = self.lgbm_model.predict_proba(X)
        else:
            lgbm_proba = None

        for i in range(len(X)):
            match_key = f"match_{i}"
            if "home_team" in features_df.columns and "away_team" in features_df.columns:
                match_key = f"{features_df.iloc[i]['home_team']}_vs_{features_df.iloc[i]['away_team']}"

            probs = {"home_win": 0.33, "draw": 0.33, "away_win": 0.33}

            if xgb_proba is not None and lgbm_proba is not None:
                # Average of both models
                avg_proba = (xgb_proba[i] + lgbm_proba[i]) / 2
                probs = {
                    "home_win": float(avg_proba[0]),
                    "draw": float(avg_proba[1]),
                    "away_win": float(avg_proba[2]),
                }
            elif xgb_proba is not None:
                probs = {
                    "home_win": float(xgb_proba[i][0]),
                    "draw": float(xgb_proba[i][1]),
                    "away_win": float(xgb_proba[i][2]),
                }
            elif lgbm_proba is not None:
                probs = {
                    "home_win": float(lgbm_proba[i][0]),
                    "draw": float(lgbm_proba[i][1]),
                    "away_win": float(lgbm_proba[i][2]),
                }

            probs = normalize_probabilities(probs)
            results[match_key] = probs

        return results

    def predict_single(
        self,
        features: dict[str, float],
    ) -> dict[str, float]:
        """Predict outcome for a single match given feature values."""
        if not self._is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        X = pd.DataFrame([features])[self._feature_columns].fillna(0)
        X = X.replace([np.inf, -np.inf], 0)

        probs = {"home_win": 0.33, "draw": 0.33, "away_win": 0.33}

        if self.xgb_model is not None:
            xgb_proba = self.xgb_model.predict_proba(X)[0]

        if self.lgbm_model is not None:
            lgbm_proba = self.lgbm_model.predict_proba(X)[0]

        if self.xgb_model is not None and self.lgbm_model is not None:
            avg_proba = (xgb_proba + lgbm_proba) / 2
            probs = {
                "home_win": float(avg_proba[0]),
                "draw": float(avg_proba[1]),
                "away_win": float(avg_proba[2]),
            }
        elif self.xgb_model is not None:
            probs = {
                "home_win": float(xgb_proba[0]),
                "draw": float(xgb_proba[1]),
                "away_win": float(xgb_proba[2]),
            }
        elif self.lgbm_model is not None:
            probs = {
                "home_win": float(lgbm_proba[0]),
                "draw": float(lgbm_proba[1]),
                "away_win": float(lgbm_proba[2]),
            }

        return normalize_probabilities(probs)

    def save_models(self, directory: str) -> None:
        """Save trained models to disk."""
        os.makedirs(directory, exist_ok=True)

        if self.xgb_model is not None:
            path = os.path.join(directory, "xgboost_model.pkl")
            with open(path, "wb") as f:
                pickle.dump(self.xgb_model, f)
            logger.info(f"Saved XGBoost model to {path}")

        if self.lgbm_model is not None:
            path = os.path.join(directory, "lightgbm_model.pkl")
            with open(path, "wb") as f:
                pickle.dump(self.lgbm_model, f)
            logger.info(f"Saved LightGBM model to {path}")

        # Save feature columns
        meta_path = os.path.join(directory, "model_metadata.pkl")
        with open(meta_path, "wb") as f:
            pickle.dump({
                "feature_columns": self._feature_columns,
                "is_trained": self._is_trained,
            }, f)

    def load_models(self, directory: str) -> None:
        """Load trained models from disk."""
        # Load metadata
        meta_path = os.path.join(directory, "model_metadata.pkl")
        if os.path.exists(meta_path):
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            self._feature_columns = meta["feature_columns"]
            self._is_trained = meta["is_trained"]

        xgb_path = os.path.join(directory, "xgboost_model.pkl")
        if os.path.exists(xgb_path):
            with open(xgb_path, "rb") as f:
                self.xgb_model = pickle.load(f)
            logger.info("Loaded XGBoost model")

        lgbm_path = os.path.join(directory, "lightgbm_model.pkl")
        if os.path.exists(lgbm_path):
            with open(lgbm_path, "rb") as f:
                self.lgbm_model = pickle.load(f)
            logger.info("Loaded LightGBM model")
