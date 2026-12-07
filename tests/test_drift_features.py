"""Form / drift features: only videos whose day-14 outcome is known (published >= 14 days
earlier) may be used, also inside every CV fold."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creator_analytics.features import (
    DRIFT_FEATURES,
    FORM_FEATURES,
    KNOWN_LAG_DAYS,
    build_base_table,
    fold_feature_frames,
    known_history,
)
from creator_analytics.models import make_chrono_cv_splits
from tests.test_fold_features import _raw

LAG = pd.Timedelta(days=KNOWN_LAG_DAYS)
PARAMS = {"top_n_hashtags": 3, "rare_min_share": 0.1, "redundancy_threshold": 1.01}


def _history_table(n_creators: int = 5, per_creator: int = 60, seed: int = 0) -> pd.DataFrame:
    """Random calendar: several videos per day, same-day and exactly-14-day ties."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_creators):
        days = rng.integers(0, 150, size=per_creator)
        hours = rng.choice([0, 12], size=per_creator)
        for i, (d, h) in enumerate(zip(days, hours)):
            rows.append(
                {
                    "video_id": f"c{c}v{i}",
                    "author_id": f"c{c}",
                    "create_dt": pd.Timestamp("2024-06-01")
                    + pd.Timedelta(days=int(d), hours=int(h)),
                    "target_abs": float(rng.normal(6 + c, 1.5)),
                }
            )
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


def _brute_force(df: pd.DataFrame, i: int) -> pd.DataFrame:
    """The creator's videos whose outcome is known when video i is published."""
    r = df.loc[i]
    known = df[(df["author_id"] == r["author_id"]) & (df["create_dt"] <= r["create_dt"] - LAG)]
    return known.sort_values("create_dt", kind="stable")


@pytest.fixture(scope="module")
def table():
    return _history_table()


def test_known_history_uses_only_videos_published_14_days_earlier(table):
    hist = known_history(table)
    has = hist["known_last_dt"].notna()
    assert has.any() and (~has).any()
    assert (hist.loc[has, "known_last_dt"] <= table.loc[has, "create_dt"] - LAG).all()
    assert (hist.loc[has, "days_since_known"] >= KNOWN_LAG_DAYS).all()
    for i in table.index:
        known = _brute_force(table, i)
        assert hist.loc[i, "known_n_log"] == pytest.approx(np.log1p(len(known)))
        if known.empty:
            assert hist.loc[i, ["known_med10", "known_last", "form_std10"]].isna().all()
            continue
        y = known["target_abs"]
        assert hist.loc[i, "known_med10"] == pytest.approx(y.tail(10).median())
        assert hist.loc[i, "known_mean10"] == pytest.approx(y.tail(10).mean())
        assert hist.loc[i, "known_med30"] == pytest.approx(y.tail(30).median())
        assert hist.loc[i, "known_last"] == pytest.approx(y.iloc[-1])


def test_known_history_ignores_outcomes_not_yet_known(table):
    hist = known_history(table)
    rng = np.random.default_rng(1)
    changed = rng.random(len(table)) < 0.3
    perturbed = table.assign(target_abs=np.where(changed, 99.0, table["target_abs"]))
    hist2 = known_history(perturbed)
    cols = ["known_med10", "known_mean10", "known_med30", "known_last"] + FORM_FEATURES
    for i in table.index:
        if not changed[_brute_force(table, i).index].any():
            pd.testing.assert_series_equal(hist2.loc[i, cols], hist.loc[i, cols], check_names=False)
    # a video's own outcome and anything published in the 14 days before it never count
    for i in table.index[:40]:
        r = table.loc[i]
        recent = (table["author_id"] == r["author_id"]) & (
            table["create_dt"] > r["create_dt"] - LAG
        )
        h3 = known_history(table.assign(target_abs=np.where(recent, -50.0, table["target_abs"])))
        pd.testing.assert_series_equal(h3.loc[i, cols], hist.loc[i, cols], check_names=False)


def _base_with_targets(seed: int = 0, val_shift: tuple | None = None):
    videos, creator_daily = _raw(n_creators=4, per_creator=40, seed=seed)
    rng = np.random.default_rng(seed)
    videos["target_abs"] = rng.normal(6, 1.5, size=len(videos))
    base, groups = build_base_table(videos, creator_daily)
    if val_shift is not None:  # rebuild with changed outcomes of the given rows
        idx, value = val_shift
        ids = set(base.iloc[idx]["video_id"])
        videos.loc[videos["video_id"].isin(ids), "target_abs"] = value
        base, groups = build_base_table(videos, creator_daily)
    return base, groups


def test_drift_inside_a_fold_uses_known_videos_and_the_fold_train_baseline():
    base, groups = _base_with_targets()
    assert groups["form"] == FORM_FEATURES
    tr, va = make_chrono_cv_splits(
        base["author_id"], base["create_dt"], n_splits=3, val_frac=0.15, embargo_days=14
    )[1]
    X_tr, X_va, sel = fold_feature_frames(base, groups, tr, va, **PARAMS)
    assert set(DRIFT_FEATURES) <= set(sel.features)

    # the fold's validation outcomes change nothing on the fold's train rows
    base2, _ = _base_with_targets(val_shift=(va, 50.0))
    X_tr2, X_va2, sel2 = fold_feature_frames(base2, groups, tr, va, **PARAMS)
    assert sel2.features == sel.features
    pd.testing.assert_frame_equal(X_tr2, X_tr)

    # validation rows: median of the last 10 known outcomes minus the fold-train median
    fold_base = base.iloc[tr].groupby("author_id")["target_abs"].median()
    checked = 0
    for k, row in enumerate(va):
        r = base.iloc[row]
        known = base[
            (base["author_id"] == r["author_id"]) & (base["create_dt"] <= r["create_dt"] - LAG)
        ]
        if known.empty:
            continue
        expected = (
            known.sort_values("create_dt")["target_abs"].tail(10).median()
            - fold_base[r["author_id"]]
        )
        assert X_va["drift_med10"].iloc[k] == pytest.approx(expected, rel=1e-5, abs=1e-5)
        checked += 1
    assert checked > 0
