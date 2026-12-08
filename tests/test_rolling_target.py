"""Rolling target: the baseline may only use videos whose day-14 outcome is already known."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creator_analytics.targets import (
    ROLL_EXCLUDED,
    add_rolling_target,
    rolling_baseline,
    target_column,
)

LAG = 14


def _videos(n_creators: int = 4, per_creator: int = 40, seed: int = 0) -> pd.DataFrame:
    """Creators posting every 1–3 days, so gaps of exactly 13 and 14 days occur."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_creators):
        t = pd.Timestamp("2024-06-01 12:00") + pd.Timedelta(hours=int(rng.integers(24)))
        for i in range(per_creator):
            t += pd.Timedelta(days=int(rng.integers(1, 4)))
            rows.append(
                {
                    "video_id": f"c{c}v{i}",
                    "author_id": f"c{c}",
                    "create_dt": t,
                    "target_abs": float(rng.normal(6 + c, 1.5)),
                }
            )
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed)  # order must not matter
    df.index = [f"r{i}" for i in range(len(df))]
    return df


def _brute_force(df: pd.DataFrame, n: int = 10, min_known: int = 5) -> pd.DataFrame:
    """For every video: scan all videos, keep those known at its publish time."""
    out = {}
    for i, row in df.iterrows():
        known = df[
            (df["author_id"] == row["author_id"])
            & (df["create_dt"] <= row["create_dt"] - pd.Timedelta(days=LAG))
            & df["target_abs"].notna()
        ].sort_values("create_dt")
        last = known["target_abs"].iloc[-n:]
        base = float(last.median()) if len(known) >= min_known else np.nan
        out[i] = {"roll_n_known": len(known), "roll_baseline": base}
    return pd.DataFrame.from_dict(out, orient="index").loc[df.index]


def _uses_only_known(df: pd.DataFrame, lag_days: int) -> bool:
    got = rolling_baseline(df, lag_days=lag_days)
    ref = _brute_force(df)
    same_n = (got["roll_n_known"].to_numpy() == ref["roll_n_known"].to_numpy()).all()
    same_base = np.allclose(got["roll_baseline"], ref["roll_baseline"], equal_nan=True)
    return bool(same_n and same_base)


def test_baseline_matches_brute_force():
    assert _uses_only_known(_videos(), lag_days=LAG)


def test_lag_13_days_is_caught():
    """A baseline that also uses videos published 13 days earlier must fail the check."""
    assert not _uses_only_known(_videos(), lag_days=13)


@pytest.mark.parametrize("lag_days, leaks", [(14, False), (13, True)])
def test_unknown_outcomes_do_not_change_the_baseline(lag_days, leaks):
    """Changing the outcome of every video not yet known leaves video i's baseline as is."""
    df = _videos(seed=1)
    base = rolling_baseline(df, lag_days=lag_days)["roll_baseline"]
    changed = []
    for i in df.index[:60]:
        row = df.loc[i]
        unknown = (df["author_id"] == row["author_id"]) & (
            df["create_dt"] > row["create_dt"] - pd.Timedelta(days=LAG)
        )
        noisy = df.copy()
        noisy.loc[unknown, "target_abs"] += 100.0
        new = rolling_baseline(noisy, lag_days=lag_days)["roll_baseline"].loc[i]
        changed.append(not np.isclose(new, base.loc[i], equal_nan=True))
    assert any(changed) is leaks


def test_videos_exactly_14_days_earlier_are_known():
    t0 = pd.Timestamp("2024-06-01")
    df = pd.DataFrame(
        {
            "author_id": "a",
            "create_dt": [t0 + pd.Timedelta(days=d) for d in [0, 1, 2, 3, 4, 18]],
            "target_abs": [1.0, 2.0, 3.0, 4.0, 5.0, 9.0],
        }
    )
    got = rolling_baseline(df)
    # day 18: videos of days 0..4 are all >= 14 days earlier
    assert got["roll_n_known"].iloc[-1] == 5 and got["roll_baseline"].iloc[-1] == 3.0
    df.loc[5, "create_dt"] = t0 + pd.Timedelta(days=17, hours=23)
    assert rolling_baseline(df)["roll_n_known"].iloc[-1] == 4  # day-4 video not known yet


def test_last_n_known_and_min_known():
    t0 = pd.Timestamp("2024-01-01")
    days = list(range(20)) + [60]
    df = pd.DataFrame(
        {
            "author_id": "a",
            "create_dt": [t0 + pd.Timedelta(days=d) for d in days],
            "target_abs": [float(d) for d in days],
        }
    )
    got = rolling_baseline(df, n=10, min_known=5)
    assert got["roll_n_known"].iloc[-1] == 20
    assert got["roll_baseline"].iloc[-1] == np.median(np.arange(10, 20))  # last 10 known
    # day 18: days 0..4 known -> 5 known, baseline exists; day 17: 4 known -> excluded
    assert got["roll_baseline"].iloc[18] == 2.0
    assert np.isnan(got["roll_baseline"].iloc[17])


def test_add_rolling_target_marks_excluded_rows():
    df = _videos(n_creators=2, per_creator=15)
    df["create_time"] = df["create_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out = add_rolling_target(df.drop(columns="create_dt"))
    excluded = out["roll_exclude_reason"].eq(ROLL_EXCLUDED)
    assert excluded.any() and (~excluded).any()
    assert out.loc[excluded, "target_roll"].isna().all()
    assert (out.loc[excluded, "roll_n_known"] < 5).all()
    assert out.loc[~excluded, "target_roll"].notna().all()
    np.testing.assert_allclose(
        out.loc[~excluded, "target_roll"],
        out.loc[~excluded, "target_abs"] - out.loc[~excluded, "roll_baseline"],
    )


def test_target_column_switch():
    assert target_column({}) == "target_rel"
    assert target_column({"target": {"method": "roll"}}) == "target_roll"
    with pytest.raises(ValueError):
        target_column({"target": {"method": "abs"}})
