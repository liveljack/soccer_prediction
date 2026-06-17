"""Data collection and management for international football results."""

import json
import logging
import os
from datetime import datetime
from typing import Optional

import pandas as pd

from src.utils.config import DataConfig, get_config

logger = logging.getLogger(__name__)


class DataCollector:
    """Collects and manages international football match data."""

    def __init__(self, config: Optional[DataConfig] = None):
        self.config = config or get_config().data
        os.makedirs(self.config.data_dir, exist_ok=True)
        self._results: Optional[pd.DataFrame] = None
        self._goalscorers: Optional[pd.DataFrame] = None
        self._shootouts: Optional[pd.DataFrame] = None

    @property
    def results_path(self) -> str:
        return os.path.join(self.config.data_dir, self.config.historical_data_file)

    @property
    def goalscorers_path(self) -> str:
        return os.path.join(self.config.data_dir, self.config.goalscorers_file)

    @property
    def shootouts_path(self) -> str:
        return os.path.join(self.config.data_dir, self.config.shootouts_file)

    def download_data(self) -> None:
        """Download international football results from GitHub/Kaggle source."""
        logger.info("Downloading international football results data...")

        try:
            logger.info(f"Fetching results from {self.config.kaggle_results_url}")
            results_df = pd.read_csv(self.config.kaggle_results_url)
            results_df.to_csv(self.results_path, index=False)
            logger.info(f"Downloaded {len(results_df)} match results to {self.results_path}")
        except Exception as e:
            logger.warning(f"Failed to download results: {e}")
            if os.path.exists(self.results_path):
                logger.info("Using cached results data")
            else:
                raise RuntimeError("No results data available")

        try:
            logger.info(f"Fetching goalscorers from {self.config.kaggle_goalscorers_url}")
            goalscorers_df = pd.read_csv(self.config.kaggle_goalscorers_url)
            goalscorers_df.to_csv(self.goalscorers_path, index=False)
            logger.info(f"Downloaded {len(goalscorers_df)} goalscorer records to {self.goalscorers_path}")
        except Exception as e:
            logger.warning(f"Failed to download goalscorers: {e}")

        try:
            logger.info(f"Fetching shootouts from {self.config.kaggle_shootouts_url}")
            shootouts_df = pd.read_csv(self.config.kaggle_shootouts_url)
            shootouts_df.to_csv(self.shootouts_path, index=False)
            logger.info(f"Downloaded {len(shootouts_df)} shootout records to {self.shootouts_path}")
        except Exception as e:
            logger.warning(f"Failed to download shootouts: {e}")

    def load_results(self, refresh: bool = False) -> pd.DataFrame:
        """
        Load match results data.

        Args:
            refresh: If True, re-download data from source

        Returns:
            DataFrame with match results
        """
        if self._results is not None and not refresh:
            return self._results

        if refresh or not os.path.exists(self.results_path):
            self.download_data()

        df = pd.read_csv(self.results_path)
        df = self._clean_results(df)
        self._results = df
        logger.info(f"Loaded {len(df)} match results")
        return df

    def load_goalscorers(self) -> Optional[pd.DataFrame]:
        """Load goalscorer data if available."""
        if self._goalscorers is not None:
            return self._goalscorers

        if not os.path.exists(self.goalscorers_path):
            try:
                self.download_data()
            except Exception:
                return None

        if os.path.exists(self.goalscorers_path):
            df = pd.read_csv(self.goalscorers_path)
            self._goalscorers = df
            return df
        return None

    def load_shootouts(self) -> Optional[pd.DataFrame]:
        """Load shootout data if available."""
        if self._shootouts is not None:
            return self._shootouts

        if not os.path.exists(self.shootouts_path):
            try:
                self.download_data()
            except Exception:
                return None

        if os.path.exists(self.shootouts_path):
            df = pd.read_csv(self.shootouts_path)
            self._shootouts = df
            return df
        return None

    def _clean_results(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and standardize the results DataFrame."""
        # Standardize column names
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

        # Parse dates
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"])

        # Ensure required columns exist
        required_cols = ["date", "home_team", "away_team", "home_score", "away_score"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' not found in results data")

        # Convert scores to integers
        df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce").astype("Int64")
        df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce").astype("Int64")
        df = df.dropna(subset=["home_score", "away_score"])

        # Add outcome column
        df["outcome"] = df.apply(
            lambda r: "home_win" if r["home_score"] > r["away_score"]
            else ("away_win" if r["home_score"] < r["away_score"] else "draw"),
            axis=1,
        )

        # Add goal difference
        df["goal_diff"] = df["home_score"] - df["away_score"]
        df["total_goals"] = df["home_score"] + df["away_score"]

        # Add year for filtering
        df["year"] = df["date"].dt.year

        # Standardize tournament name
        if "tournament" in df.columns:
            df["tournament"] = df["tournament"].fillna("Friendly")
            df["is_friendly"] = df["tournament"].str.lower().str.contains("friendly")
            df["is_world_cup"] = df["tournament"].str.lower().str.contains("world cup") & ~df["tournament"].str.lower().str.contains("qualif")
            df["is_qualifier"] = df["tournament"].str.lower().str.contains("qualif")
        else:
            df["tournament"] = "Unknown"
            df["is_friendly"] = False
            df["is_world_cup"] = False
            df["is_qualifier"] = False

        # Neutral venue flag
        if "neutral" in df.columns:
            df["neutral"] = df["neutral"].fillna(False).astype(bool)
        else:
            df["neutral"] = True  # Default to neutral for international matches

        # Sort by date
        df = df.sort_values("date").reset_index(drop=True)

        return df

    def get_recent_results(
        self,
        team: str,
        n_matches: int = 10,
        cutoff_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Get the N most recent results for a team."""
        df = self.load_results()
        if cutoff_date:
            df = df[df["date"] <= cutoff_date]

        mask = (df["home_team"] == team) | (df["away_team"] == team)
        return df[mask].tail(n_matches)

    def get_head_to_head(
        self,
        team_a: str,
        team_b: str,
        cutoff_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Get head-to-head results between two teams."""
        df = self.load_results()
        if cutoff_date:
            df = df[df["date"] <= cutoff_date]

        mask = (
            ((df["home_team"] == team_a) & (df["away_team"] == team_b))
            | ((df["home_team"] == team_b) & (df["away_team"] == team_a))
        )
        return df[mask]

    def get_teams_list(self) -> list[str]:
        """Get a list of all teams in the dataset."""
        df = self.load_results()
        # Only include teams with recent activity (last 4 years)
        recent = df[df["year"] >= df["year"].max() - 4]
        teams = sorted(set(recent["home_team"].unique()) | set(recent["away_team"].unique()))
        return teams

    def filter_by_date_range(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        tournament: Optional[str] = None,
    ) -> pd.DataFrame:
        """Filter results by date range and optionally tournament."""
        df = self.load_results()

        if start_date:
            df = df[df["date"] >= start_date]
        if end_date:
            df = df[df["date"] <= end_date]
        if tournament:
            df = df[df["tournament"].str.contains(tournament, case=False, na=False)]

        return df

    def get_world_cup_data(self) -> pd.DataFrame:
        """Get all World Cup match data."""
        df = self.load_results()
        return df[df["is_world_cup"]]
