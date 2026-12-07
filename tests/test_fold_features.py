"""Per-fold preprocessing: a CV fold's fitted statistics must not see its validation videos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creator_analytics.features import (
    EMOTIONS,
    build_base_table,
    build_feature_table,
    fit_transform_features,
    fold_feature_frames,
)
from creator_analytics.models import FoldData, make_chrono_cv_splits, search_xgboost

PARAMS = {"top_n_hashtags": 3, "rare_min_share": 0.1, "redundancy_threshold": 0.95}
TAGS = ["fyp", "dance", "food", "cats", "diy", "news"]
TOPICS = ["Life", "Dance", "Food", "Beauty"]


def _raw(n_creators: int = 4, per_creator: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows, snaps = [], []
    for c in range(n_creators):
        days = np.sort(rng.choice(120, size=per_creator, replace=False))
        for i, d in enumerate(days):
            t = pd.Timestamp("2024-06-01") + pd.Timedelta(days=int(d), hours=int(rng.integers(24)))
            emo = rng.dirichlet(np.ones(6))
            rows.append(
                {
                    "video_id": f"c{c}v{i}",
                    "author_id": f"c{c}",
                    "split": "train",
                    "create_time": t.strftime("%Y-%m-%d %H:%M:%S"),
                    "create_date": t.strftime("%Y-%m-%d"),
                    "duration": float(rng.integers(5, 180)),
                    "ratio": rng.choice(["540p", "720p", "1080p"]),
                    "created_by_ai": 0.0,
                    "is_english": int(rng.integers(2)),
                    "desc": "x" * int(rng.integers(0, 80)),
                    "sticker_text": None if rng.random() < 0.5 else "y" * int(rng.integers(1, 30)),
                    "hashtags": np.array(
                        [{"hashtag_name": t_} for t_ in rng.choice(TAGS, rng.integers(0, 3))]
                    ),
                    "transcript": None,
                    **{
                        e: (np.nan if rng.random() < 0.1 else float(p))
                        for e, p in zip(EMOTIONS, emo)
                    },
                    "topic": rng.choice(TOPICS),
                    "music_id": f"m{rng.integers(10)}",
                    "music_owner_id": "x",
                    "music_title": "song",
                    "music_selected_from": rng.choice(["original", "single_song"]),
                }
            )
        for d in range(-5, 125, 3):
            snaps.append(
                {
                    "author_id": f"c{c}",
                    "date": (pd.Timestamp("2024-06-01") + pd.Timedelta(days=d)).strftime(
                        "%Y-%m-%d"
                    ),
                    "follower_count": 1000.0 + 10 * d + c,
                    "following_count": 50.0,
                    "total_favorited": 100 + 5 * d,
                    "video_count": 10.0 + d / 3,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(snaps)


@pytest.fixture(scope="module")
def base():
    videos, creator_daily = _raw()
    return build_base_table(videos, creator_daily)


@pytest.fixture(scope="module")
def fold(base):
    table, _ = base
    folds = make_chrono_cv_splits(
        table["author_id"], table["create_dt"], n_splits=3, val_frac=0.15, embargo_days=7
    )
    return folds[1]


def _perturb_rows(table: pd.DataFrame, idx: np.ndarray) -> pd.DataFrame:
    """Change every input of the fitted steps on the given rows."""
    out = table.copy()
    rows = out.index[idx]
    out.loc[rows, "duration_log"] = 99.0
    out.loc[rows, "desc_len_log"] = np.nan
    out.loc[rows, "sticker_len_log"] = -50.0
    out.loc[rows, EMOTIONS] = np.nan
    out.loc[rows, "followers_log"] = np.nan
    out.loc[rows, "topic"] = "Brand_new_topic"
    out.loc[rows, "ratio"] = "4k"
    out["hashtag_list"] = out["hashtag_list"].astype(object)
    for r in rows:
        out.at[r, "hashtag_list"] = ["valonly_a", "valonly_b"]
    out["hashtag_set"] = out["hashtag_list"].apply(set)
    out.loc[rows, "n_hashtags"] = 2
    return out


def test_fold_statistics_do_not_depend_on_validation_videos(base, fold):
    table, groups = base
    tr, va = fold
    X_tr, X_va, sel = fold_feature_frames(table, groups, tr, va, **PARAMS)
    X_tr2, X_va2, sel2 = fold_feature_frames(_perturb_rows(table, va), groups, tr, va, **PARAMS)

    # same columns (top hashtags, category levels, redundancy filter) and same train matrix
    assert sel2.features == sel.features
    assert sel2.redundant == sel.redundant and sel2.zero_variance == sel.zero_variance
    pd.testing.assert_frame_equal(X_tr2, X_tr)
    assert not any(c.startswith("ht_valonly") for c in X_va2.columns)
    assert not any("Brand_new_topic" in c or c.endswith("4k") for c in X_va2.columns)

    # validation rows: NaN filled from the fold's train rows, unseen levels -> other
    assert not X_va2.isna().any().any()
    if "topic_other" in X_va2.columns:
        assert (X_va2["topic_other"] == 1).all()


def test_vs_creator_reference_is_median_of_fold_train_videos(base, fold):
    table, groups = base
    tr, va = fold
    keep_all = {**PARAMS, "redundancy_threshold": 1.01}  # keep duration_log_vs_creator
    _, X_va, _ = fold_feature_frames(_perturb_rows(table, va), groups, tr, va, **keep_all)
    train_rows = table.iloc[tr]
    med = train_rows.groupby("author_id")["duration_log"].median()
    expected = 99.0 - table.iloc[va]["author_id"].map(med).to_numpy()
    np.testing.assert_allclose(X_va["duration_log_vs_creator"].to_numpy(), expected, rtol=1e-5)
    # every train video of the fold is earlier than the creator's validation videos
    first_val = table.iloc[va].groupby("author_id")["create_dt"].min()
    assert (train_rows["create_dt"] < train_rows["author_id"].map(first_val)).all()


def test_fold_train_rows_match_a_full_fit_on_the_same_rows(base, fold):
    table, groups = base
    tr, va = fold
    X_tr, _, _ = fold_feature_frames(table, groups, tr, va, **PARAMS)
    only_train = table.iloc[tr].copy()
    only_train["split"] = "train"
    full, sel, _ = fit_transform_features(only_train, groups, **PARAMS)
    pd.testing.assert_frame_equal(X_tr, full[sel.features].astype("float32"))


def test_exclude_groups_removes_group_but_keeps_derived_columns():
    videos, creator_daily = _raw()
    _, sel, extra = build_feature_table(
        videos, creator_daily, exclude_groups=["emotions"], **PARAMS
    )
    assert "emotions" not in sel.groups
    assert not set(EMOTIONS + ["emotion_max", "emotion_missing"]) & set(sel.features)
    assert "emotion_max_vs_creator" in sel.features
    assert extra["excluded_groups"] == ["emotions"]


def test_search_accepts_fold_data(base, fold):
    table, groups = base
    tr, va = fold
    X_tr, X_va, sel = fold_feature_frames(table, groups, tr, va, **PARAMS)
    full, full_sel, _ = fit_transform_features(table, groups, **PARAMS)
    y = pd.Series(np.random.default_rng(1).normal(size=len(table)))
    model = search_xgboost(
        full[full_sel.features],
        y,
        table["author_id"],
        n_iter=1,
        cv=[FoldData(X_tr, X_va, tr, va, sel.groups)],
        target_abs=y,
    )
    assert np.isfinite(model.cv_rmse)
