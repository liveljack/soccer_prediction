"""
Feature engineering for football match prediction.

Creates predictive features from historical match data including:
- Team form (recent performance)
- Elo rating features
- Head-to-head statistics
- Goal scoring/conceding trends
- Tournament-specific performance
- Home/away advantage metrics
"""

import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from src.models.elo import EloRatingSystem
from src.models.poisson import PoissonGoalModel
from src.utils.config import get_config
from src.utils.helpers import safe_divide

logger = logging.getLogger(__name__)


class FeatureBuilder:
    """Builds features for ML-based match prediction."""

    def __init__(
        self,
        elo_system: Optional[EloRatingSystem] = None,
        poisson_model: Optional[PoissonGoalModel] = None,
    ):
        self.config = get_config()
        self.elo = elo_system
        self.poisson = poisson_model
        # Stateful team stats preserved after training for prediction
        self._team_stats: dict = {}
        self._h2h_stats: dict = {}

    def build_features(
        self,
        matches: pd.DataFrame,
        is_training: bool = True,
    ) -> pd.DataFrame:
        """
        Build feature matrix from match data.

        For each match, computes features based on data available BEFORE
        that match (to avoid data leakage in training).

        Args:
            matches: DataFrame with match results
            is_training: If True, include target variable

        Returns:
            DataFrame with features (and target if training)
        """
        logger.info(f"Building features for {len(matches)} matches...")

        # Sort by date to ensure chronological processing
        matches = matches.sort_values("date").reset_index(drop=True)

        # Reset team stats so each build_features call is independent and
        # avoids double-counting when called multiple times (e.g. train then
        # train+val). Stats accumulate chronologically within this call only.
        self._team_stats = {}

        features_list = []

        for idx, row in matches.iterrows():
            home_team = row["home_team"]
            away_team = row["away_team"]
            match_date = row["date"]
            neutral = row.get("neutral", True)
            tournament = row.get("tournament", "Friendly")
            is_friendly = row.get("is_friendly", False)

            # Build features for this match
            feat = self._build_match_features(
                home_team=home_team,
                away_team=away_team,
                match_date=match_date,
                neutral=neutral,
                tournament=tournament,
                is_friendly=is_friendly,
                team_stats=self._team_stats,
            )

            # Add target variable for training
            if is_training:
                feat["target"] = row["outcome"]

            features_list.append(feat)

            # Update team stats with this match result (AFTER building features)
            self._update_team_stats(
                self._team_stats, home_team, away_team,
                int(row["home_score"]), int(row["away_score"]),
                neutral, match_date,
            )

        features_df = pd.DataFrame(features_list)

        # Add match metadata
        features_df["match_date"] = matches["date"].values
        features_df["home_team"] = matches["home_team"].values
        features_df["away_team"] = matches["away_team"].values

        logger.info(f"Built {len(features_df.columns)} features for {len(features_df)} matches")
        return features_df

    def build_single_match_features(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = True,
        tournament: str = "FIFA World Cup",
        match_date: Optional[datetime] = None,
        feature_columns: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """
        Build features for a single match prediction.

        Uses the team_stats accumulated from previous build_features() calls
        (typically from training data) to compute form, H2H, and other features.

        Args:
            home_team: Name of the home team
            away_team: Name of the away team
            neutral: Whether the match is at a neutral venue
            tournament: Tournament name
            match_date: Date of the match (defaults to now)
            feature_columns: Expected feature columns (to ensure alignment)

        Returns:
            Dict of feature values ready for ML prediction
        """
        if match_date is None:
            match_date = datetime.now()

        is_friendly = "friendly" in tournament.lower()

        feat = self._build_match_features(
            home_team=home_team,
            away_team=away_team,
            match_date=match_date,
            neutral=neutral,
            tournament=tournament,
            is_friendly=is_friendly,
            team_stats=self._team_stats,
        )

        # Ensure all expected feature columns are present
        if feature_columns:
            for col in feature_columns:
                if col not in feat:
                    feat[col] = 0.0

        return feat

    def init_team_stats_from_matches(self, matches: pd.DataFrame) -> None:
        """
        Initialize team stats from historical matches without building features.

        Useful for setting up the feature builder state before making predictions.
        """
        matches = matches.sort_values("date").reset_index(drop=True)
        for _, row in matches.iterrows():
            self._update_team_stats(
                self._team_stats,
                row["home_team"],
                row["away_team"],
                int(row["home_score"]),
                int(row["away_score"]),
                row.get("neutral", True),
                row["date"],
            )

    def _build_match_features(
        self,
        home_team: str,
        away_team: str,
        match_date: datetime,
        neutral: bool,
        tournament: str,
        is_friendly: bool,
        team_stats: dict,
    ) -> dict:
        """Build features for a single match."""
        feat = {}

        # === Elo-based features ===
        if self.elo:
            elo_home = self.elo.get_rating(home_team)
            elo_away = self.elo.get_rating(away_team)
            feat["elo_diff"] = elo_home - elo_away
            feat["elo_home"] = elo_home
            feat["elo_away"] = elo_away
            feat["elo_ratio"] = safe_divide(elo_home, elo_away, 1.0)

            # Elo-based win probabilities
            elo_probs = self.elo.predict_outcome(home_team, away_team, neutral, match_date)
            feat["elo_home_win_prob"] = elo_probs["home_win"]
            feat["elo_draw_prob"] = elo_probs["draw"]
            feat["elo_away_win_prob"] = elo_probs["away_win"]

        # === Poisson-based features ===
        if self.poisson and self.poisson._is_fitted:
            poisson_probs = self.poisson.predict_outcome(home_team, away_team, neutral)
            feat["poisson_home_win_prob"] = poisson_probs["home_win"]
            feat["poisson_draw_prob"] = poisson_probs["draw"]
            feat["poisson_away_win_prob"] = poisson_probs["away_win"]

            expected = self.poisson.get_expected_goals(home_team, away_team, neutral)
            feat["expected_home_goals"] = expected["home_expected_goals"]
            feat["expected_away_goals"] = expected["away_expected_goals"]
            feat["expected_total_goals"] = expected["total_expected_goals"]
            feat["expected_goal_diff"] = expected["home_expected_goals"] - expected["away_expected_goals"]

        # === Team form features ===
        home_stats = team_stats.get(home_team, {})
        away_stats = team_stats.get(away_team, {})

        # Recent form (last 5, 10 matches)
        for n in [5, 10]:
            self._add_form_features(feat, home_stats, "home", n)
            self._add_form_features(feat, away_stats, "away", n)

        # Home/away specific form
        self._add_venue_form_features(feat, home_stats, "home_home")
        self._add_venue_form_features(feat, away_stats, "away_away")

        # === Head-to-head features ===
        h2h = self._get_head_to_head_stats(team_stats, home_team, away_team)
        feat["h2h_home_win_rate"] = h2h["home_win_rate"]
        feat["h2h_draw_rate"] = h2h["draw_rate"]
        feat["h2h_away_win_rate"] = h2h["away_win_rate"]
        feat["h2h_avg_goals"] = h2h["avg_total_goals"]
        feat["h2h_matches"] = h2h["total_matches"]

        # === Goal scoring/conceding trends ===
        home_recent = home_stats.get("recent_matches", [])
        away_recent = away_stats.get("recent_matches", [])

        feat["home_avg_goals_scored_l5"] = self._avg_goals_scored(home_recent, 5)
        feat["home_avg_goals_conceded_l5"] = self._avg_goals_conceded(home_recent, 5)
        feat["away_avg_goals_scored_l5"] = self._avg_goals_scored(away_recent, 5)
        feat["away_avg_goals_conceded_l5"] = self._avg_goals_conceded(away_recent, 5)

        feat["home_avg_goals_scored_l10"] = self._avg_goals_scored(home_recent, 10)
        feat["away_avg_goals_scored_l10"] = self._avg_goals_scored(away_recent, 10)

        # Clean sheet rate
        feat["home_clean_sheet_rate"] = self._clean_sheet_rate(home_recent, 10)
        feat["away_clean_sheet_rate"] = self._clean_sheet_rate(away_recent, 10)

        # === Tournament features ===
        feat["is_friendly"] = int(is_friendly)
        feat["is_neutral"] = int(neutral)

        # === Comparative features ===
        feat["form_diff"] = (
            home_stats.get("win_rate_l5", 0.33) - away_stats.get("win_rate_l5", 0.33)
        )
        feat["goal_diff_form_diff"] = (
            home_stats.get("goal_diff_avg_l5", 0.0) - away_stats.get("goal_diff_avg_l5", 0.0)
        )
        feat["scoring_strength_diff"] = (
            home_stats.get("avg_scored_l5", 1.0) - away_stats.get("avg_scored_l5", 1.0)
        )
        feat["defensive_strength_diff"] = (
            away_stats.get("avg_conceded_l5", 1.0) - home_stats.get("avg_conceded_l5", 1.0)
        )

        # === Momentum features ===
        feat["home_momentum"] = self._calculate_momentum(home_recent, 5)
        feat["away_momentum"] = self._calculate_momentum(away_recent, 5)

        # === Activity features ===
        feat["home_days_since_last"] = self._days_since_last(home_stats, match_date)
        feat["away_days_since_last"] = self._days_since_last(away_stats, match_date)
        feat["home_total_matches"] = home_stats.get("total_matches", 0)
        feat["away_total_matches"] = away_stats.get("total_matches", 0)

        return feat

    def _add_form_features(self, feat: dict, stats: dict, prefix: str, n: int) -> None:
        """Add recent form features for a team."""
        key = f"win_rate_l{n}"
        feat[f"{prefix}_win_rate_l{n}"] = stats.get(key, 0.33)

        key = f"draw_rate_l{n}"
        feat[f"{prefix}_draw_rate_l{n}"] = stats.get(key, 0.33)

        key = f"loss_rate_l{n}"
        feat[f"{prefix}_loss_rate_l{n}"] = stats.get(key, 0.33)

        key = f"goal_diff_avg_l{n}"
        feat[f"{prefix}_goal_diff_l{n}"] = stats.get(key, 0.0)

        key = f"avg_scored_l{n}"
        feat[f"{prefix}_avg_scored_l{n}"] = stats.get(key, 1.0)

        key = f"avg_conceded_l{n}"
        feat[f"{prefix}_avg_conceded_l{n}"] = stats.get(key, 1.0)

    def _add_venue_form_features(self, feat: dict, stats: dict, prefix: str) -> None:
        """Add venue-specific form features."""
        feat[f"{prefix}_win_rate"] = stats.get("venue_win_rate", 0.33)
        feat[f"{prefix}_avg_scored"] = stats.get("venue_avg_scored", 1.0)
        feat[f"{prefix}_avg_conceded"] = stats.get("venue_avg_conceded", 1.0)

    def _update_team_stats(
        self,
        team_stats: dict,
        home_team: str,
        away_team: str,
        home_goals: int,
        away_goals: int,
        neutral: bool,
        match_date: datetime,
    ) -> None:
        """Update team statistics with a new match result."""
        # Determine outcomes
        if home_goals > away_goals:
            home_outcome, away_outcome = "W", "L"
        elif home_goals < away_goals:
            home_outcome, away_outcome = "L", "W"
        else:
            home_outcome, away_outcome = "D", "D"

        for team, goals_for, goals_against, outcome, is_home in [
            (home_team, home_goals, away_goals, home_outcome, not neutral),
            (away_team, away_goals, home_goals, away_outcome, False),
        ]:
            if team not in team_stats:
                team_stats[team] = {
                    "recent_matches": [],
                    "total_matches": 0,
                    "total_wins": 0,
                    "total_draws": 0,
                    "total_losses": 0,
                    "last_match_date": None,
                }

            stats = team_stats[team]
            stats["recent_matches"].append({
                "date": match_date,
                "goals_for": goals_for,
                "goals_against": goals_against,
                "outcome": outcome,
                "is_home": is_home,
            })

            # Keep only last 30 matches for efficiency
            if len(stats["recent_matches"]) > 30:
                stats["recent_matches"] = stats["recent_matches"][-30:]

            stats["total_matches"] += 1
            stats["total_wins"] += int(outcome == "W")
            stats["total_draws"] += int(outcome == "D")
            stats["total_losses"] += int(outcome == "L")
            stats["last_match_date"] = match_date

            # Update rolling form stats
            for n in [5, 10]:
                recent = stats["recent_matches"][-n:]
                stats[f"win_rate_l{n}"] = safe_divide(
                    sum(1 for m in recent if m["outcome"] == "W"), len(recent), 0.33
                )
                stats[f"draw_rate_l{n}"] = safe_divide(
                    sum(1 for m in recent if m["outcome"] == "D"), len(recent), 0.33
                )
                stats[f"loss_rate_l{n}"] = safe_divide(
                    sum(1 for m in recent if m["outcome"] == "L"), len(recent), 0.33
                )
                stats[f"goal_diff_avg_l{n}"] = safe_divide(
                    sum(m["goals_for"] - m["goals_against"] for m in recent), len(recent), 0.0
                )
                stats[f"avg_scored_l{n}"] = safe_divide(
                    sum(m["goals_for"] for m in recent), len(recent), 1.0
                )
                stats[f"avg_conceded_l{n}"] = safe_divide(
                    sum(m["goals_against"] for m in recent), len(recent), 1.0
                )

            # Venue-specific stats
            home_matches = [m for m in stats["recent_matches"] if m["is_home"]]
            if home_matches:
                stats["venue_win_rate"] = safe_divide(
                    sum(1 for m in home_matches if m["outcome"] == "W"), len(home_matches), 0.33
                )
                stats["venue_avg_scored"] = safe_divide(
                    sum(m["goals_for"] for m in home_matches), len(home_matches), 1.0
                )
                stats["venue_avg_conceded"] = safe_divide(
                    sum(m["goals_against"] for m in home_matches), len(home_matches), 1.0
                )

        # Update head-to-head stats
        h2h_key = tuple(sorted([home_team, away_team]))
        if "h2h" not in team_stats:
            team_stats["h2h"] = {}
        if h2h_key not in team_stats["h2h"]:
            team_stats["h2h"][h2h_key] = []

        # Determine H2H from home_team perspective
        team_stats["h2h"][h2h_key].append({
            "date": match_date,
            "home_team": home_team,
            "away_team": away_team,
            "home_goals": home_goals,
            "away_goals": away_goals,
            "outcome": home_outcome,
        })

    def _get_head_to_head_stats(self, team_stats: dict, home_team: str, away_team: str) -> dict:
        """Get head-to-head statistics between two teams."""
        h2h_key = tuple(sorted([home_team, away_team]))
        matches = team_stats.get("h2h", {}).get(h2h_key, [])

        if not matches:
            return {
                "home_win_rate": 0.33,
                "draw_rate": 0.33,
                "away_win_rate": 0.33,
                "avg_total_goals": 2.5,
                "total_matches": 0,
            }

        # Use recent H2H matches (last 10)
        recent = matches[-10:]
        total = len(recent)

        # Count from perspective of the current home team
        home_wins = sum(1 for m in recent if m["home_team"] == home_team and m["outcome"] == "W") + \
                     sum(1 for m in recent if m["away_team"] == home_team and m["outcome"] == "L")
        draws = sum(1 for m in recent if m["outcome"] == "D")
        away_wins = total - home_wins - draws

        avg_goals = safe_divide(
            sum(m["home_goals"] + m["away_goals"] for m in recent), total, 2.5
        )

        return {
            "home_win_rate": safe_divide(home_wins, total, 0.33),
            "draw_rate": safe_divide(draws, total, 0.33),
            "away_win_rate": safe_divide(away_wins, total, 0.33),
            "avg_total_goals": avg_goals,
            "total_matches": total,
        }

    def _avg_goals_scored(self, recent: list, n: int) -> float:
        """Average goals scored in last N matches."""
        if not recent:
            return 1.0
        matches = recent[-n:]
        return safe_divide(sum(m["goals_for"] for m in matches), len(matches), 1.0)

    def _avg_goals_conceded(self, recent: list, n: int) -> float:
        """Average goals conceded in last N matches."""
        if not recent:
            return 1.0
        matches = recent[-n:]
        return safe_divide(sum(m["goals_against"] for m in matches), len(matches), 1.0)

    def _clean_sheet_rate(self, recent: list, n: int) -> float:
        """Rate of keeping clean sheets in last N matches."""
        if not recent:
            return 0.3
        matches = recent[-n:]
        return safe_divide(sum(1 for m in matches if m["goals_against"] == 0), len(matches), 0.3)

    def _calculate_momentum(self, recent: list, n: int) -> float:
        """
        Calculate team momentum based on recent results.

        Uses exponentially weighted outcomes: W=1, D=0.5, L=0
        More recent matches get higher weight.
        """
        if not recent:
            return 0.5
        matches = recent[-n:]
        weights = np.exp(np.linspace(0, 1, len(matches)))
        scores = []
        for m in matches:
            if m["outcome"] == "W":
                scores.append(1.0)
            elif m["outcome"] == "D":
                scores.append(0.5)
            else:
                scores.append(0.0)

        if sum(weights) == 0:
            return 0.5
        return float(np.average(scores, weights=weights))

    def _days_since_last(self, stats: dict, current_date: datetime) -> float:
        """Days since the team's last match."""
        last = stats.get("last_match_date")
        if last is None:
            return 30.0  # Default if no history
        return max(0, (current_date - last).days)

    def get_feature_columns(self, features_df: pd.DataFrame) -> list[str]:
        """Get list of feature column names (excluding metadata and target)."""
        exclude = {"match_date", "home_team", "away_team", "target"}
        return [c for c in features_df.columns if c not in exclude]
