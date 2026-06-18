"""
Main application entry point for the Soccer Prediction System.

Provides CLI interface for training models, making predictions,
and evaluating accuracy.
"""

import argparse
import json
import logging
import sys

from src.pipeline.predictor import PredictionPipeline
from src.utils.config import get_config, set_config, AppConfig
from src.utils.helpers import format_prediction_summary, outcome_to_label, setup_logging

logger = logging.getLogger(__name__)


def cmd_train(args):
    """Train prediction models."""
    pipeline = PredictionPipeline()
    pipeline.initialize(force_download=args.refresh_data)

    metrics = pipeline.train_models(validation_ratio=0.2)

    print("\n" + "=" * 60)
    print("  ⚽ 模型训练完成")
    print("=" * 60)

    val_metrics = metrics.get("validation_metrics", {})
    print(f"  验证集准确率: {val_metrics.get('accuracy', 0):.4f}")
    print(f"  验证集样本数: {val_metrics.get('total_matches', 0)}")
    print(f"  正确预测数: {val_metrics.get('correct_predictions', 0)}")
    print(f"  平均RPS: {val_metrics.get('avg_rps', 0):.4f}")
    print(f"  集成模型权重: {json.dumps(metrics.get('ensemble_weights', {}), indent=4)}")

    config = get_config()
    target = config.target_accuracy
    achieved = val_metrics.get("accuracy", 0)
    if achieved >= target:
        print(f"\n  ✅ 达到目标准确率 ({achieved:.1%} >= {target:.0%})")
    else:
        print(f"\n  ⚠️  未达到目标准确率 ({achieved:.1%} < {target:.0%})")

    print("=" * 60)


def cmd_predict(args):
    """Predict a single match."""
    pipeline = PredictionPipeline()

    # Try to load trained models first
    if not pipeline.load_trained_models():
        print("未找到已训练的模型，正在训练...")
        pipeline.initialize()
        pipeline.train_models()
    else:
        pipeline.initialize()

    # Set decision strategy
    if hasattr(args, "strategy") and args.strategy:
        pipeline.set_decision_strategy(args.strategy)

    neutral = not args.home_advantage
    result = pipeline.predict_match(
        home_team=args.home,
        away_team=args.away,
        neutral=neutral,
        tournament=args.tournament,
        use_llm=not args.no_llm,
    )

    # Display result
    probs = result.get("probabilities", {})
    predicted = result.get("predicted_outcome", "")
    print(format_prediction_summary(
        args.home, args.away, probs, predicted,
    ))

    # Expected goals
    eg = result.get("expected_goals", {})
    if eg:
        print(f"  ⚽ 预期比分: {eg['home_expected_goals']} - {eg['away_expected_goals']}")
        print(f"  📊 预期总进球: {eg['total_expected_goals']}")

    # Elo ratings
    elo = result.get("elo_ratings", {})
    if elo:
        print(f"\n  📈 Elo评分:")
        print(f"     {args.home}: {elo.get(args.home, 0):.0f}")
        print(f"     {args.away}: {elo.get(args.away, 0):.0f}")
        print(f"     差值: {elo.get('difference', 0):.0f}")

    # Key factors
    factors = result.get("key_factors", [])
    if factors:
        print(f"\n  🔑 关键因素:")
        for f in factors:
            print(f"     • {f}")

    # LLM analysis
    analysis = result.get("llm_analysis", "")
    if analysis:
        print(f"\n  🤖 AI分析:")
        for line in analysis.split("\n"):
            if line.strip():
                print(f"     {line}")

    # Likely scores
    scores = result.get("likely_scores", [])
    if scores:
        print(f"\n  📋 最可能比分:")
        for s in scores:
            print(f"     {s['score']} ({s['probability']:.1%})")

    # Save result if requested
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n  💾 结果已保存到: {args.output}")


def cmd_evaluate(args):
    """Evaluate prediction accuracy."""
    pipeline = PredictionPipeline()

    if not pipeline.load_trained_models():
        print("未找到已训练的模型，正在训练...")
        pipeline.initialize()
        pipeline.train_models()
    else:
        pipeline.initialize()

    metrics = pipeline.evaluate_accuracy(sample_size=args.sample_size)

    print("\n" + "=" * 60)
    print("  📊 预测准确率评估")
    print("=" * 60)
    print(f"  总体准确率: {metrics['overall_accuracy']:.4f} ({metrics['correct_predictions']}/{metrics['total_matches']})")
    print(f"  平均RPS: {metrics['avg_rps']:.4f}")
    print(f"\n  各结果准确率:")
    for outcome, acc in metrics.get("outcome_accuracy", {}).items():
        print(f"     {outcome_to_label(outcome)}: {acc:.4f}")

    config = get_config()
    if metrics["meets_target"]:
        print(f"\n  ✅ 达到目标准确率 ({metrics['overall_accuracy']:.1%} >= {config.target_accuracy:.0%})")
    else:
        print(f"\n  ⚠️  未达到目标准确率 ({metrics['overall_accuracy']:.1%} < {config.target_accuracy:.0%})")

    print("=" * 60)


def cmd_world_cup(args):
    """Generate 2026 World Cup predictions."""
    pipeline = PredictionPipeline()

    if not pipeline.load_trained_models():
        print("未找到已训练的模型，正在训练...")
        pipeline.initialize()
        pipeline.train_models()
    else:
        pipeline.initialize()

    results = pipeline.get_world_cup_2026_predictions()

    print("\n" + "=" * 60)
    print("  🏆 2026 FIFA世界杯 预测")
    print("=" * 60)

    for r in results:
        home = r.get("home_team", "?")
        away = r.get("away_team", "?")
        probs = r.get("probabilities", {})
        predicted = r.get("predicted_outcome", "")
        confidence = r.get("confidence", 0)
        eg = r.get("expected_goals", {})

        print(f"\n  {home} vs {away}")
        print(f"    预测: {outcome_to_label(predicted)} (信心: {confidence:.1%})")
        print(f"    概率: 主胜 {probs.get('home_win', 0):.1%} / 平 {probs.get('draw', 0):.1%} / 客胜 {probs.get('away_win', 0):.1%}")
        if eg:
            print(f"    预期比分: {eg['home_expected_goals']} - {eg['away_expected_goals']}")

    # Save results
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n  💾 结果已保存到: {args.output}")


def cmd_rankings(args):
    """Display current Elo rankings."""
    pipeline = PredictionPipeline()

    if not pipeline.load_trained_models():
        pipeline.initialize()
        pipeline.train_models()
    else:
        pipeline.initialize()

    rankings = pipeline.elo.get_rankings(top_n=args.top)

    print("\n" + "=" * 50)
    print(f"  📈 Elo评分排名 (Top {args.top})")
    print("=" * 50)
    print(f"  {'排名':<6}{'球队':<25}{'Elo评分':<12}{'比赛数'}")
    print(f"  {'-'*6}{'-'*25}{'-'*12}{'-'*8}")

    for i, (team, rating, matches) in enumerate(rankings, 1):
        print(f"  {i:<6}{team:<25}{rating:<12.1f}{matches}")

    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description="⚽ 足球比赛预测系统 - 支持世界杯及各类国际赛事",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 训练模型
  python main.py train

  # 预测单场比赛
  python main.py predict --home "Brazil" --away "Germany"

  # 评估准确率
  python main.py evaluate

  # 2026世界杯预测
  python main.py world-cup

  # 查看Elo排名
  python main.py rankings --top 20
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # Train command
    train_parser = subparsers.add_parser("train", help="训练预测模型")
    train_parser.add_argument("--refresh-data", action="store_true", help="重新下载数据")
    train_parser.set_defaults(func=cmd_train)

    # Predict command
    predict_parser = subparsers.add_parser("predict", help="预测比赛结果")
    predict_parser.add_argument("--home", required=True, help="主队名称")
    predict_parser.add_argument("--away", required=True, help="客队名称")
    predict_parser.add_argument("--tournament", default="FIFA World Cup", help="赛事名称")
    predict_parser.add_argument("--home-advantage", action="store_true", help="考虑主场优势")
    predict_parser.add_argument("--no-llm", action="store_true", help="不使用LLM分析")
    predict_parser.add_argument(
        "--strategy",
        choices=["argmax", "draw_aware"],
        default="argmax",
        help="决策策略: argmax(默认,稳健) 或 draw_aware(高平局率赛事如世界杯小组赛)",
    )
    predict_parser.add_argument("--output", "-o", help="保存结果到文件")
    predict_parser.set_defaults(func=cmd_predict)

    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="评估预测准确率")
    eval_parser.add_argument("--sample-size", type=int, default=200, help="评估样本数")
    eval_parser.set_defaults(func=cmd_evaluate)

    # World Cup command
    wc_parser = subparsers.add_parser("world-cup", help="2026世界杯预测")
    wc_parser.add_argument("--output", "-o", help="保存结果到文件")
    wc_parser.set_defaults(func=cmd_world_cup)

    # Rankings command
    rank_parser = subparsers.add_parser("rankings", help="查看Elo排名")
    rank_parser.add_argument("--top", type=int, default=30, help="显示前N名")
    rank_parser.set_defaults(func=cmd_rankings)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    setup_logging()

    try:
        args.func(args)
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
