"""Utility helper functions for the soccer prediction system."""

import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure logging for the application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s - %(funcName)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning default on zero division."""
    if b == 0:
        return default
    return a / b


def normalize_probabilities(probs: dict[str, float]) -> dict[str, float]:
    """Normalize a dictionary of probabilities to sum to 1.0."""
    total = sum(probs.values())
    if total == 0:
        n = len(probs)
        return {k: 1.0 / n for k in probs}
    return {k: v / total for k, v in probs.items()}


def outcome_from_score(home_goals: int, away_goals: int) -> str:
    """Determine match outcome from score (home team perspective)."""
    if home_goals > away_goals:
        return "home_win"
    elif home_goals < away_goals:
        return "away_win"
    return "draw"


def outcome_to_label(outcome: str) -> str:
    """Convert outcome code to human-readable label."""
    labels = {
        "home_win": "主队胜",
        "away_win": "客队胜",
        "draw": "平局",
    }
    return labels.get(outcome, outcome)


def confidence_level(prob: float) -> str:
    """Convert probability to confidence level label."""
    if prob >= 0.6:
        return "高信心"
    elif prob >= 0.45:
        return "中等信心"
    return "低信心"


def calculate_rps(probabilities: dict[str, float], actual: str) -> float:
    """
    Calculate Ranked Probability Score (RPS) for a prediction.

    Lower RPS indicates better calibrated predictions.

    Args:
        probabilities: Dict with 'home_win', 'draw', 'away_win' probabilities
        actual: The actual outcome ('home_win', 'draw', 'away_win')

    Returns:
        RPS value (lower is better)
    """
    # Order: home_win, draw, away_win
    order = ["home_win", "draw", "away_win"]
    p = [probabilities.get(o, 0.0) for o in order]
    r = [1.0 if o == actual else 0.0 for o in order]

    # Cumulative sums
    cum_p = np.cumsum(p)
    cum_r = np.cumsum(r)

    # RPS formula
    rps = np.mean((cum_p - cum_r) ** 2)
    return float(rps)


def calculate_brier_score(probability: float, actual: bool) -> float:
    """
    Calculate Brier score for a binary prediction.

    Args:
        probability: Predicted probability
        actual: Whether the event actually occurred

    Returns:
        Brier score (lower is better)
    """
    return float((probability - int(actual)) ** 2)


def format_prediction_summary(
    home_team: str,
    away_team: str,
    probabilities: dict[str, float],
    predicted_outcome: str,
    analysis: str = "",
) -> str:
    """Format a prediction summary for display."""
    p = probabilities
    lines = [
        f"{'=' * 50}",
        f"  ⚽ 比赛预测: {home_team} vs {away_team}",
        f"{'=' * 50}",
        f"  📊 预测概率:",
        f"     {home_team} 胜: {p.get('home_win', 0):.1%}",
        f"     平局:      {p.get('draw', 0):.1%}",
        f"     {away_team} 胜: {p.get('away_win', 0):.1%}",
        f"",
        f"  🏆 预测结果: {outcome_to_label(predicted_outcome)} "
        f"({confidence_level(max(p.values()))})",
    ]

    if analysis:
        lines.append(f"")
        lines.append(f"  📝 分析:")
        for line in analysis.split("\n"):
            lines.append(f"     {line}")

    lines.append(f"{'=' * 50}")
    return "\n".join(lines)
