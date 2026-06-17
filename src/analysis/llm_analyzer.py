"""
LLM-based analysis module for match prediction explainability.

Uses GLM model to generate human-readable analysis and insights
for match predictions, providing context that statistical models alone cannot.
"""

import json
import logging
from typing import Any, Optional

from src.utils.config import LLMConfig, get_config

logger = logging.getLogger(__name__)


class LLMAnalyzer:
    """
    LLM-powered match analysis and explanation generator.

    Uses GLM model via Anthropic-compatible API to generate:
    - Match preview analysis
    - Prediction explanation
    - Key factor analysis
    - Comparative team assessment
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or get_config().llm
        self._client = None

    def _get_client(self):
        """Get or create the Anthropic client."""
        if self._client is None:
            try:
                import anthropic
                self._client = anthropic.Anthropic(
                    api_key=self.config.api_key,
                    base_url=self.config.base_url,
                    timeout=self.config.timeout_ms / 1000.0,
                )
            except ImportError:
                logger.warning("anthropic package not available. Install with: pip install anthropic")
                raise
        return self._client

    def analyze_prediction(
        self,
        home_team: str,
        away_team: str,
        prediction: dict[str, Any],
        tournament: str = "FIFA World Cup",
        language: str = "zh",
    ) -> str:
        """
        Generate detailed analysis for a match prediction.

        Args:
            home_team: Name of the home team
            away_team: Name of the away team
            prediction: Prediction result from EnsemblePredictor
            tournament: Tournament name
            language: Output language ("zh" for Chinese, "en" for English)

        Returns:
            Analysis text in the specified language
        """
        prompt = self._build_analysis_prompt(
            home_team, away_team, prediction, tournament, language
        )

        try:
            client = self._get_client()
            response = client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            analysis = response.content[0].text
            logger.info(f"Generated LLM analysis for {home_team} vs {away_team}")
            return analysis

        except Exception as e:
            logger.warning(f"LLM analysis failed: {e}. Using template fallback.")
            return self._template_analysis(home_team, away_team, prediction, language)

    def generate_match_preview(
        self,
        home_team: str,
        away_team: str,
        prediction: dict[str, Any],
        tournament: str = "FIFA World Cup",
        language: str = "zh",
    ) -> str:
        """
        Generate a comprehensive match preview.

        Combines statistical predictions with qualitative analysis.
        """
        probs = prediction.get("probabilities", {})
        expected_goals = prediction.get("expected_goals", {})
        key_factors = prediction.get("key_factors", [])
        model_agreement = prediction.get("model_agreement", {})
        elo_ratings = prediction.get("elo_ratings", {})

        if language == "zh":
            prompt = f"""请为以下{tournament}比赛生成一份详细的赛前分析报告：

比赛：{home_team} vs {away_team}

【统计预测数据】
- {home_team} 胜率: {probs.get('home_win', 0):.1%}
- 平局概率: {probs.get('draw', 0):.1%}
- {away_team} 胜率: {probs.get('away_win', 0):.1%}
- 预期比分: {expected_goals.get('home_expected_goals', 0)} - {expected_goals.get('away_expected_goals', 0)}
- 预期总进球: {expected_goals.get('total_expected_goals', 0)}

【Elo评分】
- {home_team}: {elo_ratings.get(home_team, 0)}
- {away_team}: {elo_ratings.get(away_team, 0)}
- 差值: {elo_ratings.get('difference', 0)}

【模型分析】
- 关键因素: {', '.join(key_factors) if key_factors else '无'}
- 模型一致性: {'所有模型一致' if model_agreement.get('all_agree') else '模型存在分歧'}
- 一致率: {model_agreement.get('agreement_rate', 0):.0%}

请从以下几个方面进行分析（中文输出）：
1. 两队整体实力对比
2. 进攻与防守能力分析
3. 比赛关键因素
4. 预测理由说明
5. 可能的意外因素

请确保分析基于以上统计数据，给出专业、客观的判断。"""
        else:
            prompt = f"""Generate a detailed match preview for this {tournament} match:

Match: {home_team} vs {away_team}

[Statistical Predictions]
- {home_team} Win: {probs.get('home_win', 0):.1%}
- Draw: {probs.get('draw', 0):.1%}
- {away_team} Win: {probs.get('away_win', 0):.1%}
- Expected Score: {expected_goals.get('home_expected_goals', 0)} - {expected_goals.get('away_expected_goals', 0)}
- Expected Total Goals: {expected_goals.get('total_expected_goals', 0)}

[Elo Ratings]
- {home_team}: {elo_ratings.get(home_team, 0)}
- {away_team}: {elo_ratings.get(away_team, 0)}
- Difference: {elo_ratings.get('difference', 0)}

[Model Analysis]
- Key Factors: {', '.join(key_factors) if key_factors else 'None'}
- Model Agreement: {'All models agree' if model_agreement.get('all_agree') else 'Models disagree'}
- Agreement Rate: {model_agreement.get('agreement_rate', 0):.0%}

Please analyze:
1. Overall team strength comparison
2. Attack and defense analysis
3. Key match factors
4. Prediction reasoning
5. Potential upset factors

Base your analysis on the statistical data provided above."""

        try:
            client = self._get_client()
            response = client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        except Exception as e:
            logger.warning(f"LLM preview generation failed: {e}")
            return self._template_analysis(home_team, away_team, prediction, language)

    def generate_tournament_forecast(
        self,
        predictions: list[dict],
        tournament: str = "2026 FIFA World Cup",
        language: str = "zh",
    ) -> str:
        """
        Generate a tournament-level forecast summary.

        Args:
            predictions: List of prediction results
            tournament: Tournament name
            language: Output language

        Returns:
            Tournament forecast text
        """
        # Summarize predictions
        summary_lines = []
        for pred in predictions[:20]:  # Limit to first 20 matches
            home = pred.get("home_team", "?")
            away = pred.get("away_team", "?")
            probs = pred.get("probabilities", {})
            predicted = pred.get("predicted_outcome", "?")
            summary_lines.append(
                f"- {home} vs {away}: 预测={predicted}, "
                f"概率(主胜/平/客胜)={probs.get('home_win', 0):.0%}/{probs.get('draw', 0):.0%}/{probs.get('away_win', 0):.0%}"
            )

        summary = "\n".join(summary_lines)

        if language == "zh":
            prompt = f"""请为{tournament}的以下比赛预测结果生成一份赛程展望：

{summary}

请分析：
1. 哪些比赛最有可能出现冷门？
2. 哪些强队的表现最值得关注？
3. 整体赛事走势预判
4. 关键比赛节点分析

请用中文输出，给出专业分析。"""
        else:
            prompt = f"""Generate a tournament forecast for {tournament}:

{summary}

Please analyze:
1. Which matches are most likely to see upsets?
2. Which strong teams should be watched closely?
3. Overall tournament trajectory
4. Key match analysis"""

        try:
            client = self._get_client()
            response = client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        except Exception as e:
            logger.warning(f"LLM tournament forecast failed: {e}")
            return "LLM分析暂时不可用。"

    def _build_analysis_prompt(
        self,
        home_team: str,
        away_team: str,
        prediction: dict,
        tournament: str,
        language: str,
    ) -> str:
        """Build the analysis prompt for the LLM."""
        probs = prediction.get("probabilities", {})
        key_factors = prediction.get("key_factors", [])

        if language == "zh":
            return f"""分析{tournament}比赛预测：

{home_team} vs {away_team}

预测概率：
- {home_team}胜: {probs.get('home_win', 0):.1%}
- 平局: {probs.get('draw', 0):.1%}
- {away_team}胜: {probs.get('away_win', 0):.1%}

关键因素：{', '.join(key_factors) if key_factors else '无'}

请用2-3句话简要解释这个预测的合理性（中文）。"""
        else:
            return f"""Analyze this {tournament} match prediction:

{home_team} vs {away_team}

Predicted probabilities:
- {home_team} Win: {probs.get('home_win', 0):.1%}
- Draw: {probs.get('draw', 0):.1%}
- {away_team} Win: {probs.get('away_win', 0):.1%}

Key factors: {', '.join(key_factors) if key_factors else 'None'}

Please explain this prediction in 2-3 sentences."""

    def _template_analysis(
        self,
        home_team: str,
        away_team: str,
        prediction: dict,
        language: str,
    ) -> str:
        """Fallback template-based analysis when LLM is unavailable."""
        probs = prediction.get("probabilities", {})
        key_factors = prediction.get("key_factors", [])
        predicted = prediction.get("predicted_outcome", "")
        expected_goals = prediction.get("expected_goals", {})

        if language == "zh":
            outcome_map = {"home_win": f"{home_team}胜", "draw": "平局", "away_win": f"{away_team}胜"}
            lines = [
                f"【比赛分析】{home_team} vs {away_team}",
                f"",
                f"预测结果：{outcome_map.get(predicted, predicted)}",
                f"概率分布：{home_team}胜 {probs.get('home_win', 0):.1%} / 平局 {probs.get('draw', 0):.1%} / {away_team}胜 {probs.get('away_win', 0):.1%}",
            ]
            if expected_goals:
                lines.append(f"预期比分：{expected_goals.get('home_expected_goals', 0)} - {expected_goals.get('away_expected_goals', 0)}")
            if key_factors:
                lines.append(f"关键因素：{'; '.join(key_factors)}")
            return "\n".join(lines)
        else:
            lines = [
                f"Match Analysis: {home_team} vs {away_team}",
                f"",
                f"Prediction: {predicted}",
                f"Probabilities: {home_team} Win {probs.get('home_win', 0):.1%} / Draw {probs.get('draw', 0):.1%} / {away_team} Win {probs.get('away_win', 0):.1%}",
            ]
            if expected_goals:
                lines.append(f"Expected Score: {expected_goals.get('home_expected_goals', 0)} - {expected_goals.get('away_expected_goals', 0)}")
            if key_factors:
                lines.append(f"Key Factors: {'; '.join(key_factors)}")
            return "\n".join(lines)
