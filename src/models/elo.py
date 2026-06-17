"""
Elo Rating System for international football teams.

Based on the World Football Elo Ratings system (eloratings.net),
adapted for match outcome prediction with time decay and home advantage.
"""

import json
import logging
import math
import os
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.config import EloConfig, get_config
from src.utils.helpers import safe_divide

logger = logging.getLogger(__name__)


class EloRatingSystem:
    """
    Elo rating system for international football teams.

    Implements the standard Elo formula with modifications for football:
    - Draw probability
    - Home advantage adjustment
    - Time decay for older matches
    - Match importance weighting (World Cup > Friendly)
    """

    # Match importance multipliers
    TOURNAMENT_WEIGHTS = {
        "world_cup": 60.0,
        "continental_cup": 50.0,
        "qualifier": 40.0,
        "nations_league": 40.0,
        "confederations_cup": 50.0,
        "friendly": 20.0,
        "other": 25.0,
    }

    # Goal difference multipliers (Elo K-factor adjustment)
    GOAL_DIFF_MULTIPLIERS = {
        0: 1.0,
        1: 1.0,
        2: 1.5,
        3: 1.75,
        4: 1.875,
    }

    def __init__(self, config: Optional[EloConfig] = None):
        self.config = config or get_config().elo
        self.ratings: dict[str, float] = {}
        self.match_counts: dict[str, int] = {}
        self._last_update: dict[str, datetime] = {}

    def _get_tournament_weight(self, tournament: str, is_friendly: bool = False) -> float:
        """Get importance weight based on tournament type."""
        tournament_lower = tournament.lower()

        if is_friendly or "friendly" in tournament_lower:
            return self.TOURNAMENT_WEIGHTS["friendly"]
        elif "world cup" in tournament_lower and "qualif" not in tournament_lower:
            return self.TOURNAMENT_WEIGHTS["world_cup"]
        elif "euro" in tournament_lower or "copa america" in tournament_lower or "asian cup" in tournament_lower or "africa cup" in tournament_lower or "gold cup" in tournament_lower:
            if "qualif" in tournament_lower:
                return self.TOURNAMENT_WEIGHTS["qualifier"]
            return self.TOURNAMENT_WEIGHTS["continental_cup"]
        elif "qualif" in tournament_lower:
            return self.TOURNAMENT_WEIGHTS["qualifier"]
        elif "nations league" in tournament_lower or "uefa nations" in tournament_lower:
            return self.TOURNAMENT_WEIGHTS["nations_league"]
        elif "confederation" in tournament_lower:
            return self.TOURNAMENT_WEIGHTS["confederations_cup"]
        else:
            return self.TOURNAMENT_WEIGHTS["other"]

    def _get_goal_diff_multiplier(self, goal_diff: int) -> float:
        """Get K-factor multiplier based on goal difference."""
        abs_diff = abs(goal_diff)
        if abs_diff in self.GOAL_DIFF_MULTIPLIERS:
            return self.GOAL_DIFF_MULTIPLIERS[abs_diff]
        # For larger differences, use incremental formula
        return 1.875 + (abs_diff - 4) * 0.125

    def _get_k_factor(self, team: str, goal_diff: int, tournament_weight: float) -> float:
        """Calculate effective K-factor for a team."""
        base_k = self.config.k_factor

        # Adjust for match count (new teams get higher K)
        matches = self.match_counts.get(team, 0)
        if matches < self.config.min_matches:
            count_factor = 1.5  # Higher K for new teams
        else:
            count_factor = 1.0

        # Goal difference multiplier
        gd_multiplier = self._get_goal_diff_multiplier(goal_diff)

        return base_k * count_factor * gd_multiplier * (tournament_weight / 40.0)

    def expected_score(self, rating_a: float, rating_b: float, neutral: bool = True) -> float:
        """
        Calculate expected score (win probability) for team A vs team B.

        Args:
            rating_a: Elo rating of team A (home team if not neutral)
            rating_b: Elo rating of team B (away team if not neutral)
            neutral: Whether the match is at a neutral venue

        Returns:
            Expected score for team A (0 to 1)
        """
        if neutral:
            dr = rating_a - rating_b
        else:
            dr = rating_a - rating_b + self.config.home_advantage

        return 1.0 / (1.0 + 10.0 ** (-dr / 400.0))

    def predict_outcome(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = False,
        date: Optional[datetime] = None,
    ) -> dict[str, float]:
        """
        Predict match outcome probabilities using Elo ratings.

        Args:
            home_team: Name of the home team
            away_team: Name of the away team
            neutral: Whether the match is at a neutral venue
            date: Date of the match (for time decay)

        Returns:
            Dict with 'home_win', 'draw', 'away_win' probabilities
        """
        rating_home = self.ratings.get(home_team, self.config.initial_rating)
        rating_away = self.ratings.get(away_team, self.config.initial_rating)

        # Apply time decay if date provided
        if date:
            rating_home = self._apply_time_decay(home_team, rating_home, date)
            rating_away = self._apply_time_decay(away_team, rating_away, date)

        # Expected score for home team
        exp_home = self.expected_score(rating_home, rating_away, neutral)

        # Convert expected score to win/draw/loss probabilities
        # Using the standard Elo-to-probability conversion for football
        # Draw probability peaks when teams are evenly matched
        draw_prob = self._draw_probability(rating_home, rating_away, neutral)

        home_win_prob = exp_home - draw_prob / 2
        away_win_prob = (1 - exp_home) - draw_prob / 2

        # Ensure probabilities are non-negative and sum to 1
        probs = {
            "home_win": max(home_win_prob, 0.01),
            "draw": max(draw_prob, 0.01),
            "away_win": max(away_win_prob, 0.01),
        }
        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}

        return probs

    def _draw_probability(self, rating_home: float, rating_away: float, neutral: bool = True) -> float:
        """
        Estimate draw probability based on rating difference.

        Draw probability is highest when teams are evenly matched
        and decreases as the rating gap increases.
        """
        if neutral:
            dr = rating_home - rating_away
        else:
            dr = rating_home - rating_away + self.config.home_advantage

        # Draw probability model: peaks at ~28% when teams are equal,
        # decreases as gap increases
        # Based on empirical analysis of international football
        base_draw_prob = 0.28
        decay = math.exp(-abs(dr) / 400.0)
        return base_draw_prob * decay

    def _apply_time_decay(self, team: str, rating: float, match_date: datetime) -> float:
        """Apply time decay to rating based on inactivity."""
        last_match = self._last_update.get(team)
        if last_match is None:
            return rating

        days_inactive = (match_date - last_match).days
        if days_inactive <= 0:
            return rating

        # Decay towards initial rating over time
        decay_factor = math.exp(-self.config.decay_rate * days_inactive / 365.0)
        return rating * decay_factor + self.config.initial_rating * (1 - decay_factor)

    def update_ratings(
        self,
        home_team: str,
        away_team: str,
        home_goals: int,
        away_goals: int,
        neutral: bool = False,
        tournament: str = "Friendly",
        is_friendly: bool = False,
        date: Optional[datetime] = None,
    ) -> None:
        """
        Update Elo ratings after a match result.

        Args:
            home_team: Name of the home team
            away_team: Name of the away team
            home_goals: Goals scored by home team
            away_goals: Goals scored by away team
            neutral: Whether the match was at a neutral venue
            tournament: Tournament name
            is_friendly: Whether the match was a friendly
            date: Date of the match
        """
        # Initialize ratings for new teams
        if home_team not in self.ratings:
            self.ratings[home_team] = self.config.initial_rating
        if away_team not in self.ratings:
            self.ratings[away_team] = self.config.initial_rating

        rating_home = self.ratings[home_team]
        rating_away = self.ratings[away_team]

        # Apply time decay
        if date:
            rating_home = self._apply_time_decay(home_team, rating_home, date)
            rating_away = self._apply_time_decay(away_team, rating_away, date)

        # Expected scores
        exp_home = self.expected_score(rating_home, rating_away, neutral)
        exp_away = 1.0 - exp_home

        # Actual scores (2 for win, 1 for draw, 0 for loss)
        goal_diff = home_goals - away_goals
        if goal_diff > 0:
            actual_home = 1.0
        elif goal_diff < 0:
            actual_home = 0.0
        else:
            actual_home = 0.5

        actual_away = 1.0 - actual_home

        # Tournament weight and K-factor
        tournament_weight = self._get_tournament_weight(tournament, is_friendly)
        k_home = self._get_k_factor(home_team, goal_diff, tournament_weight)
        k_away = self._get_k_factor(away_team, -goal_diff, tournament_weight)

        # Update ratings
        new_rating_home = rating_home + k_home * (actual_home - exp_home)
        new_rating_away = rating_away + k_away * (actual_away - exp_away)

        self.ratings[home_team] = new_rating_home
        self.ratings[away_team] = new_rating_away

        # Update match counts and last match date
        self.match_counts[home_team] = self.match_counts.get(home_team, 0) + 1
        self.match_counts[away_team] = self.match_counts.get(away_team, 0) + 1
        if date:
            self._last_update[home_team] = date
            self._last_update[away_team] = date

    def build_ratings_from_history(self, matches: pd.DataFrame) -> None:
        """
        Build Elo ratings from historical match data.

        Processes matches chronologically to build up-to-date ratings.

        Args:
            matches: DataFrame with match results, sorted by date
        """
        logger.info(f"Building Elo ratings from {len(matches)} historical matches...")
        self.ratings = {}
        self.match_counts = {}
        self._last_update = {}

        for _, row in matches.iterrows():
            self.update_ratings(
                home_team=row["home_team"],
                away_team=row["away_team"],
                home_goals=int(row["home_score"]),
                away_goals=int(row["away_score"]),
                neutral=row.get("neutral", True),
                tournament=row.get("tournament", "Friendly"),
                is_friendly=row.get("is_friendly", False),
                date=row["date"] if "date" in row.index else None,
            )

        logger.info(f"Built ratings for {len(self.ratings)} teams")

    def get_rating(self, team: str) -> float:
        """Get the current Elo rating for a team."""
        return self.ratings.get(team, self.config.initial_rating)

    def get_rankings(self, top_n: int = 50) -> list[tuple[str, float, int]]:
        """Get top N teams by Elo rating."""
        sorted_ratings = sorted(
            self.ratings.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        return [(team, rating, self.match_counts.get(team, 0)) for team, rating in sorted_ratings[:top_n]]

    def save_ratings(self, filepath: str) -> None:
        """Save current ratings to a JSON file."""
        data = {
            "ratings": self.ratings,
            "match_counts": self.match_counts,
            "last_update": {k: v.isoformat() if isinstance(v, datetime) else str(v) for k, v in self._last_update.items()},
        }
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved Elo ratings to {filepath}")

    def load_ratings(self, filepath: str) -> None:
        """Load ratings from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.ratings = data["ratings"]
        self.match_counts = data.get("match_counts", {})
        last_update = data.get("last_update", {})
        self._last_update = {
            k: datetime.fromisoformat(v) if isinstance(v, str) else v
            for k, v in last_update.items()
        }
        logger.info(f"Loaded Elo ratings for {len(self.ratings)} teams from {filepath}")
