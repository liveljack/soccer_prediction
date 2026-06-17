"""
Poisson Goal Model for football match prediction.

Implements the Dixon-Coles model (extension of Poisson regression) for
predicting match outcomes based on expected goals.

The model estimates lambda (expected goals) for each team based on:
- Team attacking strength
- Team defensive vulnerability
- Home advantage
- Time decay for recent form emphasis
"""

import logging
import math
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from src.utils.config import PoissonConfig, get_config
from src.utils.helpers import safe_divide

logger = logging.getLogger(__name__)


class PoissonGoalModel:
    """
    Dixon-Coles Poisson model for football match prediction.

    Models the number of goals scored by each team as independent
    Poisson variables with a low-score adjustment (Dixon-Coles rho parameter).
    """

    def __init__(self, config: Optional[PoissonConfig] = None):
        self.config = config or get_config().poisson
        self.team_attack: dict[str, float] = {}
        self.team_defense: dict[str, float] = {}
        self.home_advantage: float = 1.0
        self.rho: float = self.config.rho  # Dixon-Coles adjustment
        self._avg_home_goals: float = self.config.base_home_goals
        self._avg_away_goals: float = self.config.base_away_goals
        self._is_fitted: bool = False

    def _compute_expected_goals(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = False,
    ) -> tuple[float, float]:
        """
        Compute expected goals for both teams.

        Args:
            home_team: Name of the home team
            away_team: Name of the away team
            neutral: Whether the match is at a neutral venue

        Returns:
            Tuple of (expected_home_goals, expected_away_goals)
        """
        attack_home = self.team_attack.get(home_team, 1.0)
        defense_home = self.team_defense.get(home_team, 1.0)
        attack_away = self.team_attack.get(away_team, 1.0)
        defense_away = self.team_defense.get(away_team, 1.0)

        # Expected goals = attack strength * opponent defense vulnerability * base rate
        home_adv = self.config.home_advantage_factor if not neutral else 1.0

        lambda_home = attack_home * defense_away * self._avg_home_goals * home_adv
        lambda_away = attack_away * defense_home * self._avg_away_goals

        # Ensure reasonable range
        lambda_home = max(0.1, min(lambda_home, 6.0))
        lambda_away = max(0.1, min(lambda_away, 6.0))

        return lambda_home, lambda_away

    def _dixon_coles_adjustment(
        self,
        home_goals: int,
        away_goals: int,
        lambda_home: float,
        lambda_away: float,
    ) -> float:
        """
        Apply Dixon-Coles adjustment for low-scoring matches.

        The adjustment increases the probability of 0-0, 1-0, 0-1, and 1-1 results
        while decreasing others, better reflecting real football score distributions.
        """
        if home_goals == 0 and away_goals == 0:
            return 1.0 - self.rho * lambda_home * lambda_away
        elif home_goals == 0 and away_goals == 1:
            return 1.0 + self.rho * lambda_home
        elif home_goals == 1 and away_goals == 0:
            return 1.0 + self.rho * lambda_away
        elif home_goals == 1 and away_goals == 1:
            return 1.0 - self.rho
        return 1.0

    def predict_outcome(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = False,
        max_goals: int = 8,
    ) -> dict[str, float]:
        """
        Predict match outcome probabilities using Poisson model.

        Args:
            home_team: Name of the home team
            away_team: Name of the away team
            neutral: Whether the match is at a neutral venue
            max_goals: Maximum goals to consider per team

        Returns:
            Dict with 'home_win', 'draw', 'away_win' probabilities
        """
        lambda_home, lambda_away = self._compute_expected_goals(home_team, away_team, neutral)

        home_win_prob = 0.0
        draw_prob = 0.0
        away_win_prob = 0.0

        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                # Base Poisson probability
                p_home = poisson.pmf(i, lambda_home)
                p_away = poisson.pmf(j, lambda_away)
                p_base = p_home * p_away

                # Dixon-Coles adjustment
                tau = self._dixon_coles_adjustment(i, j, lambda_home, lambda_away)
                p = p_base * tau

                if i > j:
                    home_win_prob += p
                elif i == j:
                    draw_prob += p
                else:
                    away_win_prob += p

        # Normalize
        total = home_win_prob + draw_prob + away_win_prob
        if total == 0:
            return {"home_win": 0.4, "draw": 0.3, "away_win": 0.3}

        probs = {
            "home_win": home_win_prob / total,
            "draw": draw_prob / total,
            "away_win": away_win_prob / total,
        }
        return probs

    def predict_score_probabilities(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = False,
        max_goals: int = 6,
    ) -> dict[tuple[int, int], float]:
        """
        Predict probabilities for specific scorelines.

        Returns:
            Dict mapping (home_goals, away_goals) to probability
        """
        lambda_home, lambda_away = self._compute_expected_goals(home_team, away_team, neutral)

        scores = {}
        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                p_home = poisson.pmf(i, lambda_home)
                p_away = poisson.pmf(j, lambda_away)
                tau = self._dixon_coles_adjustment(i, j, lambda_home, lambda_away)
                scores[(i, j)] = p_home * p_away * tau

        # Normalize
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}

        return scores

    def get_expected_goals(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = False,
    ) -> dict[str, float]:
        """Get expected goals for both teams."""
        lambda_home, lambda_away = self._compute_expected_goals(home_team, away_team, neutral)
        return {
            "home_expected_goals": round(lambda_home, 2),
            "away_expected_goals": round(lambda_away, 2),
            "total_expected_goals": round(lambda_home + lambda_away, 2),
        }

    def fit(self, matches: pd.DataFrame, time_decay: float = 0.018) -> None:
        """
        Fit the Poisson model to historical match data.

        Uses maximum likelihood estimation with Dixon-Coles time decay weighting.

        Args:
            matches: DataFrame with match results
            time_decay: Time decay parameter (higher = more emphasis on recent matches)
        """
        logger.info(f"Fitting Poisson model on {len(matches)} matches...")

        # Get all teams
        teams = sorted(set(matches["home_team"].unique()) | set(matches["away_team"].unique()))
        n_teams = len(teams)
        team_idx = {team: i for i, team in enumerate(teams)}

        # Calculate baseline averages
        self._avg_home_goals = matches["home_score"].mean()
        self._avg_away_goals = matches["away_score"].mean()

        # Initialize parameters
        # attack[i], defense[i] for each team, home_advantage, rho
        init_attack = np.ones(n_teams)
        init_defense = np.ones(n_teams)
        init_home_adv = np.array([1.0])
        init_rho = np.array([self.config.rho])

        # Concatenate all parameters
        x0 = np.concatenate([init_attack, init_defense, init_home_adv, init_rho])

        # Prepare match data
        home_idx = matches["home_team"].map(team_idx).values
        away_idx = matches["away_team"].map(team_idx).values
        home_goals = matches["home_score"].values.astype(float)
        away_goals = matches["away_score"].values.astype(float)

        # Time weights (more recent = higher weight)
        if "date" in matches.columns:
            latest_date = matches["date"].max()
            days_diff = (latest_date - matches["date"]).dt.days.values
            weights = np.exp(-time_decay * days_diff / 365.0)
        else:
            weights = np.ones(len(matches))

        def neg_log_likelihood(params: np.ndarray) -> float:
            attack = params[:n_teams]
            defense = params[n_teams:2 * n_teams]
            home_adv = params[2 * n_teams]
            rho = params[2 * n_teams + 1]

            lambda_home = attack[home_idx] * defense[away_idx] * self._avg_home_goals * home_adv
            lambda_away = attack[away_idx] * defense[home_idx] * self._avg_away_goals

            # Clip to avoid log(0)
            lambda_home = np.clip(lambda_home, 0.01, 10.0)
            lambda_away = np.clip(lambda_away, 0.01, 10.0)

            # Poisson log-likelihood
            ll_home = home_goals * np.log(lambda_home) - lambda_home - np.array([math.lgamma(int(g) + 1) for g in home_goals])
            ll_away = away_goals * np.log(lambda_away) - lambda_away - np.array([math.lgamma(int(g) + 1) for g in away_goals])

            # Dixon-Coles adjustment (simplified for optimization)
            # Only apply to 0-0, 1-0, 0-1, 1-1 scores
            dc_adj = np.ones(len(matches))
            mask_00 = (home_goals == 0) & (away_goals == 0)
            mask_01 = (home_goals == 0) & (away_goals == 1)
            mask_10 = (home_goals == 1) & (away_goals == 0)
            mask_11 = (home_goals == 1) & (away_goals == 1)

            dc_adj[mask_00] = np.log(np.maximum(1 - rho * lambda_home[mask_00] * lambda_away[mask_00], 0.01))
            dc_adj[mask_01] = np.log(np.maximum(1 + rho * lambda_home[mask_01], 0.01))
            dc_adj[mask_10] = np.log(np.maximum(1 + rho * lambda_away[mask_10], 0.01))
            dc_adj[mask_11] = np.log(np.maximum(1 - rho, 0.01))

            # Replace NaN/inf with 0 for non-adjusted scores
            dc_adj = np.where(np.isfinite(dc_adj), dc_adj, 0.0)

            total_ll = (ll_home + ll_away + dc_adj) * weights

            # Sum constraint: average attack = 1, average defense = 1
            constraint_penalty = 100 * ((np.mean(attack) - 1.0) ** 2 + (np.mean(defense) - 1.0) ** 2)

            return -np.sum(total_ll) + constraint_penalty

        # Optimize
        try:
            result = minimize(
                neg_log_likelihood,
                x0,
                method="L-BFGS-B",
                options={"maxiter": 500, "ftol": 1e-6},
            )

            attack = result.x[:n_teams]
            defense = result.x[n_teams:2 * n_teams]
            self.home_advantage = result.x[2 * n_teams]
            self.rho = result.x[2 * n_teams + 1]

            for team, idx in team_idx.items():
                self.team_attack[team] = float(attack[idx])
                self.team_defense[team] = float(defense[idx])

            self._is_fitted = True
            logger.info(f"Poisson model fitted: {len(self.team_attack)} teams, "
                        f"home_advantage={self.home_advantage:.3f}, rho={self.rho:.4f}")

        except Exception as e:
            logger.warning(f"Poisson model optimization failed: {e}. Using simple estimation.")
            self._fit_simple(matches)

    def _fit_simple(self, matches: pd.DataFrame) -> None:
        """Simple fitting fallback using average goals scored/conceded."""
        teams = set(matches["home_team"].unique()) | set(matches["away_team"].unique())
        self._avg_home_goals = matches["home_score"].mean()
        self._avg_away_goals = matches["away_score"].mean()

        for team in teams:
            home_matches = matches[matches["home_team"] == team]
            away_matches = matches[matches["away_team"] == team]

            # Attack: average goals scored relative to baseline
            goals_scored = (
                home_matches["home_score"].sum() + away_matches["away_score"].sum()
            )
            matches_played = len(home_matches) + len(away_matches)
            attack = safe_divide(goals_scored, matches_played * self._avg_home_goals, 1.0)

            # Defense: average goals conceded relative to baseline
            goals_conceded = (
                home_matches["away_score"].sum() + away_matches["home_score"].sum()
            )
            defense = safe_divide(goals_conceded, matches_played * self._avg_away_goals, 1.0)

            self.team_attack[team] = float(attack)
            self.team_defense[team] = float(defense)

        self._is_fitted = True
        logger.info(f"Poisson model fitted (simple): {len(self.team_attack)} teams")
