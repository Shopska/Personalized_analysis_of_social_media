"""Tests for creator_analytics.fe_eval (feature-engineering experiment harness)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creator_analytics import fe_eval
from creator_analytics.models import make_chrono_cv_splits

RF = {"n_estimators": 10, "min_samples_leaf": 5, "max_features": 0.5, "max_depth": None}


def _spec() -> dict:
    return {
        "features": [
            "duration_log",
            "joy",
            "emotion_max",
            "emotion_entropy",
            "dominant_emotion_joy",
            "emotion_max_vs_creator",
            "duration_log_vs_creator",
            "topic_food",
        ],
        "groups": {
            "format": ["duration_log"],
            "emotions": ["joy", "emotion_max", "emotion_entropy"],
            "vs_creator": ["emotion_max_vs_creator", "duration_log_vs_creator"],
            "cat_dominant_emotion": ["dominant_emotion_joy"],
            "cat_topic": ["topic_food"],
        },
    }


def _train(n_creators: int = 5, per: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(n_creators):
        t0 = pd.Timestamp("2024-06-01")
        for i in range(per):
            rows.append({"author_id": f"c{a}", "create_dt": t0 + pd.Timedelta(days=2 * i)})
    df = pd.DataFrame(rows)
    df["x1"] = rng.normal(size=len(df))
    df["x2"] = rng.normal(size=len(df))
    df["noise"] = rng.normal(size=len(df))
    df["target_abs"] = 2 * df["x1"] + df["author_id"].str[1].astype(int) + rng.normal(size=len(df))
    df["target_rel"] = df["target_abs"] - df.groupby("author_id")["target_abs"].transform("median")
    return df


def test_resolve_features_drops_all_emotion_features():
    spec = _spec()
    kept, dropped = fe_eval.resolve_features(
        spec,
        exclude_groups=["emotions", "cat_dominant_emotion"],
        exclude_prefixes=["emotion_", "dominant_emotion"],
    )
    assert kept == ["duration_log", "duration_log_vs_creator", "topic_food"]
    assert set(dropped) == set(spec["features"]) - set(kept)
    assert set(fe_eval.emotion_features(spec)) == set(dropped)


def test_resolve_features_unknown_group_raises():
    with pytest.raises(KeyError):
        fe_eval.resolve_features(_spec(), exclude_groups=["emotionz"])


@pytest.mark.parametrize(
    "cand, verdict, n_better",
    [([0.9, 0.9, 0.9], "better", 3), ([1.1, 1.2, 1.1], "worse", 0), ([0.9, 1.1, 0.9], "mixed", 2)],
)
def test_compare_folds(cand, verdict, n_better):
    cmp = fe_eval.compare_folds([1.0, 1.0, 1.0], cand)
    assert cmp["verdict"] == verdict
    assert cmp["n_folds_better"] == n_better
    assert cmp["delta_mean"] == pytest.approx(np.mean(cand) - 1.0)


def test_compare_folds_zero_delta_is_not_better():
    assert fe_eval.compare_folds([1.0, 1.0], [1.0, 0.9])["verdict"] == "mixed"


def test_compare_folds_length_mismatch():
    with pytest.raises(ValueError):
        fe_eval.compare_folds([1.0, 1.0], [1.0])


def test_cv_per_fold_and_signal():
    df = _train()
    folds = make_chrono_cv_splits(df["author_id"], df["create_dt"], n_splits=3, val_frac=0.15)
    good = fe_eval.cv_per_fold(df, ["x1", "x2"], folds, RF)
    bad = fe_eval.cv_per_fold(df, ["noise"], folds, RF)
    assert list(good["fold"]) == [1, 2, 3]
    assert {"rmse", "spearman", "median_creator_spearman", "n_train", "n_val"} <= set(good)
    assert fe_eval.compare_folds(bad["rmse"], good["rmse"])["verdict"] == "better"


def test_cv_per_fold_missing_feature():
    df = _train()
    folds = make_chrono_cv_splits(df["author_id"], df["create_dt"], n_splits=2)
    with pytest.raises(KeyError):
        fe_eval.cv_per_fold(df, ["x1", "nope"], folds, RF)


def test_baseline_roundtrip_and_fold_check(tmp_path):
    df = _train()
    folds = make_chrono_cv_splits(df["author_id"], df["create_dt"], n_splits=3, val_frac=0.15)
    res = fe_eval.cv_per_fold(df, ["x1"], folds, RF)
    path = tmp_path / "b.json"
    fe_eval.save_baseline(path, "S0", ["x1"], ["joy"], res, RF, folds)
    b = fe_eval.load_baseline(path)
    assert b["features"] == ["x1"] and len(b["cv_rmse_per_fold"]) == 3
    fe_eval.check_same_folds(b, folds)  # same folds: no error
    other = make_chrono_cv_splits(df["author_id"], df["create_dt"], n_splits=2)
    with pytest.raises(RuntimeError):
        fe_eval.check_same_folds(b, other)


def test_load_baseline_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        fe_eval.load_baseline(tmp_path / "none.json")


def test_append_log(tmp_path):
    path = tmp_path / "log.csv"
    fe_eval.append_log(path, {"step": 0, "name": "a", "rmse_per_fold": [1.0, 0.99]})
    log = fe_eval.append_log(path, {"step": 1, "name": "b", "verdict": "better"})
    assert list(log["name"]) == ["a", "b"]
    assert list(log.columns) == fe_eval.LOG_COLUMNS


def test_cv_per_fold_accepts_per_fold_feature_data():
    """FoldData path gives the same numbers as index folds when the matrices match."""
    from creator_analytics.models import FoldData

    df = _train()
    folds = make_chrono_cv_splits(df["author_id"], df["create_dt"], n_splits=3, val_frac=0.15)
    feats = ["x1", "x2"]
    fold_data = [FoldData(df.iloc[tr][feats], df.iloc[va][feats], tr, va) for tr, va in folds]
    a = fe_eval.cv_per_fold(df, feats, folds, RF)
    b = fe_eval.cv_per_fold(df, [feats] * len(folds), fold_data, RF)
    pd.testing.assert_frame_equal(a, b)
    assert fe_eval.fold_signature(fold_data) == fe_eval.fold_signature(folds)
    with pytest.raises(ValueError):
        fe_eval.cv_per_fold(df, feats, fold_data, RF)


def test_cv_per_fold_rolling_target_skips_missing_rows_and_keeps_folds():
    """target_roll: not re-centred, NaN rows left out of fit and scoring, folds unchanged."""
    df = _train()
    df["target_roll"] = df["target_rel"] + 0.3
    first = df.groupby("author_id").cumcount() < 10  # no known history yet
    df.loc[first, "target_roll"] = np.nan
    folds = make_chrono_cv_splits(df["author_id"], df["create_dt"], n_splits=3, val_frac=0.15)
    res = fe_eval.cv_per_fold(df, ["x1", "x2"], folds, RF, target="target_roll")
    assert list(res["n_train"]) == [len(tr) for tr, _ in folds]
    for (tr, va), (_, r) in zip(folds, res.iterrows()):
        assert r["n_fit"] == df["target_roll"].iloc[tr].notna().sum() < len(tr)
        assert r["n_scored"] == df["target_roll"].iloc[va].notna().sum()
        y_va = df["target_roll"].iloc[va].dropna()
        assert r["rmse_zero"] == pytest.approx(np.sqrt(np.mean(y_va**2)))  # no re-centring


def test_harness_groups_include_extra_feature_set_groups():
    spec = _spec()
    spec["feature_sets"] = {
        "drift": {
            "features": spec["features"] + ["form_std10", "drift_med10"],
            "groups": {**spec["groups"], "form": ["form_std10"], "drift": ["drift_med10"]},
        }
    }
    groups = fe_eval.harness_groups(spec)
    assert groups["form"] == ["form_std10"] and groups["drift"] == ["drift_med10"]
    assert {g: groups[g] for g in spec["groups"]} == spec["groups"]
    assert set(fe_eval.harness_groups(_spec())) == set(_spec()["groups"])  # no feature_sets
