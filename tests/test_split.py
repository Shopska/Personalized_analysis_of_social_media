"""Chronological split with embargo (data.chrono_split) and chronological CV folds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creator_analytics.data import chrono_split, prepare_dataset
from creator_analytics.models import fold_relative_target, make_chrono_cv_splits

EMBARGO = 14


@pytest.fixture
def videos() -> pd.DataFrame:
    """Three creators with irregular posting (bursts and gaps) over ~4 months."""
    rng = np.random.default_rng(0)
    rows = []
    for author, n, burst in [("a", 40, False), ("b", 60, True), ("c", 35, False)]:
        start = pd.Timestamp("2024-06-24")
        if burst:
            # half the videos in the last 10 days: many get embargoed
            hours = np.r_[rng.uniform(0, 24 * 100, n // 2), rng.uniform(24 * 100, 24 * 110, n // 2)]
        else:
            hours = rng.uniform(0, 24 * 120, n)
        for i, h in enumerate(hours):
            rows.append(
                {
                    "video_id": f"{author}{i}",
                    "author_id": author,
                    "create_time": (start + pd.Timedelta(hours=float(h))).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "target_abs": rng.normal(6, 1),
                }
            )
    return pd.DataFrame(rows)


def _times(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["create_time"])


def test_chrono_split_train_is_embargoed_before_first_test(videos):
    out = chrono_split(videos, test_frac=0.2, embargo_days=EMBARGO)
    t = _times(out)
    for author, g in out.groupby("author_id"):
        tg = t[g.index]
        first_test = tg[g["split"] == "test"].min()
        last_train = tg[g["split"] == "train"].max()
        assert last_train <= first_test - pd.Timedelta(days=EMBARGO), author


def test_chrono_split_train_and_test_do_not_overlap(videos):
    out = chrono_split(videos)
    train_ids = set(out.loc[out["split"] == "train", "video_id"])
    test_ids = set(out.loc[out["split"] == "test", "video_id"])
    assert train_ids and test_ids
    assert train_ids.isdisjoint(test_ids)
    assert set(out["split"]) <= {"train", "embargo", "test"}
    assert out["video_id"].is_unique and len(out) == len(videos)


def test_chrono_split_test_is_latest_fraction_of_each_creator(videos):
    out = chrono_split(videos, test_frac=0.2)
    t = _times(out)
    for _, g in out.groupby("author_id"):
        is_test = g["split"] == "test"
        assert abs(is_test.sum() - len(g) * 0.2) < 1
        assert t[g.index][is_test].min() >= t[g.index][~is_test].max()


def test_chrono_split_embargo_is_used(videos):
    out = chrono_split(videos)
    # creator b posts in a burst right before its test period
    assert (out.loc[out["author_id"] == "b", "split"] == "embargo").sum() > 0


def test_chrono_split_recomputes_relative_target_on_train_only(videos):
    out = chrono_split(videos)
    for author, g in out.groupby("author_id"):
        med = g.loc[g["split"] == "train", "target_abs"].median()
        assert np.allclose(g["creator_baseline"], med), author
        assert np.allclose(g["target_rel"], g["target_abs"] - med), author


def test_prepare_dataset_uses_chrono_split_by_default(videos):
    engagement = pd.DataFrame(
        {"video_id": videos["video_id"], "days_since_post": 14, "play_count": 100}
    )
    df = prepare_dataset(videos.drop(columns="target_abs"), engagement, min_videos=30)
    assert df.attrs["split_method"] == "chrono_embargo"
    assert set(df["split"]) == {"train", "embargo", "test"}


# ------------------------------------------------------------------ #
# Chronological CV                                                     #
# ------------------------------------------------------------------ #


def test_chrono_cv_respects_time_and_embargo_within_each_creator(videos):
    train = chrono_split(videos).query("split == 'train'").reset_index(drop=True)
    t = _times(train)
    splits = make_chrono_cv_splits(train["author_id"], t, n_splits=3, val_frac=0.1)
    assert len(splits) == 3
    for tr_idx, val_idx in splits:
        assert len(tr_idx) and len(val_idx)
        assert set(tr_idx).isdisjoint(val_idx)
        tr, vl = train.iloc[tr_idx], train.iloc[val_idx]
        for author in vl["author_id"].unique():
            first_val = t[vl.index[vl["author_id"] == author]].min()
            tr_a = t[tr.index[tr["author_id"] == author]]
            if len(tr_a):
                assert tr_a.max() <= first_val - pd.Timedelta(days=EMBARGO)


def test_chrono_cv_is_expanding_window(videos):
    train = chrono_split(videos).query("split == 'train'").reset_index(drop=True)
    splits = make_chrono_cv_splits(train["author_id"], _times(train), n_splits=3, val_frac=0.1)
    sizes = [len(tr) for tr, _ in splits]
    assert sizes == sorted(sizes)
    vals = [set(v) for _, v in splits]
    assert all(a.isdisjoint(b) for i, a in enumerate(vals) for b in vals[i + 1 :])


def test_fold_relative_target_uses_fold_train_only():
    target_abs = np.array([1.0, 3.0, 100.0, 10.0, 20.0])
    authors = pd.Series(["a", "a", "a", "b", "b"])
    y = fold_relative_target(target_abs, authors, np.array([0, 1, 3]))
    assert np.allclose(y, [-1.0, 1.0, 98.0, 0.0, 10.0])
