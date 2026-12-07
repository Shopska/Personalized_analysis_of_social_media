"""experiments.md rows and leaderboard.csv carry the split they were evaluated on."""

from __future__ import annotations

import pandas as pd

from creator_analytics.evaluate import log_experiment, update_leaderboard

METRICS = {"rmse": 0.9, "r2": 0.1, "spearman": 0.3}


def test_log_experiment_writes_split_column_and_dedups_per_split(tmp_path):
    path = tmp_path / "experiments.md"
    for split in ["random", "chrono_embargo", "chrono_embargo"]:
        log_experiment(
            path, "B2_XGB", "2026-11-27", "105 global", "B2", {}, None, METRICS, split=split
        )
    text = path.read_text(encoding="utf-8")
    assert "| Date | Name | Split |" in text
    assert text.count("| B2_XGB | random |") == 1
    assert text.count("| B2_XGB | chrono_embargo |") == 1
    log_experiment(
        path, "B2_XGB", "2026-11-28", "97 global", "B2", {}, None, METRICS, split="chrono_embargo"
    )
    text = path.read_text(encoding="utf-8")
    assert text.count("| B2_XGB | chrono_embargo |") == 2  # new feature set, old row kept


def test_update_leaderboard_keeps_other_splits(tmp_path):
    path = tmp_path / "leaderboard.csv"
    pd.DataFrame({"rank": [1, 2], "model": ["B1_RF", "B2_XGB"], "rmse": [0.91, 0.92]}).to_csv(
        path, index=False
    )
    new = pd.DataFrame({"split": "chrono_embargo", "rank": [1], "model": ["B2_XGB"], "rmse": [1.0]})
    update_leaderboard(path, new)
    update_leaderboard(path, new)  # idempotent
    out = pd.read_csv(path)
    assert out.columns[0] == "split"
    assert (out["split"] == "random").sum() == 2
    assert (out["split"] == "chrono_embargo").sum() == 1
