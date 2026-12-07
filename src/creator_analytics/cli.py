"""Single entry point: ``python -m creator_analytics <command>``.

Commands
--------
data-summary    Print dataset size before and after filtering.
build           Split (config ``split``), targets and features -> ``data/processed``.
train           Tune and train A1/A2 + global B1 (RF), B2 (XGBoost), C1 (LightGBM).
evaluate        Test metrics -> leaderboard.csv, experiments.md, metrics.json.

The split and CV scheme come from ``config/default.yaml`` (chronological split with a
14-day embargo, chronological CV); see :mod:`creator_analytics.pipeline`.
"""

from __future__ import annotations

import argparse
import logging
import sys

from creator_analytics.config import load_config
from creator_analytics.data import filter_creators, load_raw_table
from creator_analytics.utils import set_seed, setup_logging

logger = logging.getLogger(__name__)


def cmd_data_summary(config: dict) -> int:
    """Print basic dataset stats: videos, creators, before and after filtering."""
    data_cfg = config["data"]
    author_column = data_cfg["author_column"]
    min_videos = data_cfg["min_videos_per_creator"]

    df = load_raw_table(config["paths"]["raw_dir"], "videos")
    filtered = filter_creators(df, author_column, min_videos)

    logger.info("Raw dataset: %d videos, %d creators", len(df), df[author_column].nunique())
    logger.info(
        "With >= %d videos per creator: %d videos, %d creators",
        min_videos,
        len(filtered),
        filtered[author_column].nunique(),
    )
    return 0


def cmd_build(config: dict) -> int:
    from creator_analytics.pipeline import build_processed

    build_processed(config)
    return 0


def cmd_train(config: dict) -> int:
    from creator_analytics.pipeline import train_models

    train_models(config)
    return 0


def cmd_evaluate(config: dict) -> int:
    from creator_analytics.pipeline import evaluate_models, predictions_path

    if not predictions_path(config).exists():
        logger.error("%s not found — run `train` first.", predictions_path(config))
        return 1
    board = evaluate_models(config)
    logger.info("\n%s", board[["rank", "model", "rmse", "spearman"]].to_string(index=False))
    return 0


COMMANDS = {
    "data-summary": cmd_data_summary,
    "build": cmd_build,
    "train": cmd_train,
    "evaluate": cmd_evaluate,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m creator_analytics",
        description="Explainable-ML analysis of TikTok creator performance.",
    )
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--override", action="append", default=[])
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("data-summary")
    subparsers.add_parser("build", help="Split, targets and features -> data/processed")
    subparsers.add_parser("train", help="Tune and train global models")
    subparsers.add_parser("evaluate", help="Evaluate trained models on the test split")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.config, args.override)
    setup_logging(config["logging"]["level"])
    set_seed(config["seed"])
    sys.exit(COMMANDS[args.command](config))
