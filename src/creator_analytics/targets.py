"""Build the prediction target from engagement_daily.

Usage
-----
>>> from creator_analytics.targets import build_target
>>> target_df = build_target(engagement, videos, day=14, mode="absolute")
>>> # or, leakage-safe relative:
>>> target_df = build_target(
...     engagement, videos, day=14, mode="relative", train_video_ids=train_ids
... )
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd


def get_nonmonotonic_video_ids(engagement: pd.DataFrame) -> frozenset[str]:
    """Return video_ids that have at least one decrease in play_count over time.

    These videos (1,240 in the full dataset) likely experienced a data-collection
    reset and should be excluded before building the target.
    """
    eng_s = engagement.sort_values(["video_id", "days_since_post"])
    diffs = eng_s.groupby("video_id")["play_count"].diff()
    return frozenset(eng_s.loc[diffs < 0, "video_id"].unique())


def build_target(
    engagement: pd.DataFrame,
    videos: pd.DataFrame,
    day: int,
    mode: str = "absolute",
    train_video_ids: Collection[str] | None = None,
) -> pd.DataFrame:
    """Build ``log1p(play_count)`` at ``day`` days after posting.

    Parameters
    ----------
    engagement :
        engagement_daily table; must have columns ``video_id``,
        ``days_since_post``, ``play_count``.
    videos :
        videos table; must have columns ``video_id``, ``author_id``.
        Only needed for mode="relative".
    day :
        Measurement point. Only videos with a record at *exactly*
        ``days_since_post == day`` are returned.  Call sites must decide
        what to do with videos that have no record at this day.
    mode :
        ``"absolute"``  — ``log1p(play_count)`` unchanged.
        ``"relative"``  — ``log1p(play_count)`` minus the per-creator
        median of ``log1p(play_count)`` in *training* videos only.
        Subtracting a creator-level baseline removes scale differences
        between big and small creators, leaving content-driven variance.
    train_video_ids :
        Required when ``mode="relative"``.  The set of ``video_id``
        values that belong to the training split.  Creator baselines are
        computed on this subset exclusively; applying them to test videos
        prevents target leakage from test set into the baseline.

    Returns
    -------
    pd.DataFrame
        Columns: ``video_id``, ``target``.  Index is reset.
        Only videos with a record at exactly ``day`` days_since_post
        appear in the output.

    Raises
    ------
    ValueError
        If ``mode`` is not ``"absolute"`` or ``"relative"``, or if
        ``mode="relative"`` is requested without ``train_video_ids``.
    """
    if mode not in ("absolute", "relative"):
        raise ValueError(f"mode must be 'absolute' or 'relative', got {mode!r}")
    if mode == "relative" and train_video_ids is None:
        raise ValueError(
            "train_video_ids is required for mode='relative' to prevent leakage: "
            "the per-creator baseline must be computed on training data only."
        )

    # Restrict to video_ids present in the videos table that was passed in.
    # Without this, engagement_daily rows for videos excluded by earlier filters
    # (e.g. min_videos_per_creator, non-monotonic exclusion) would appear in the output.
    video_ids_in_scope: frozenset[str] = frozenset(videos["video_id"])

    eng_day = (
        engagement.loc[
            (engagement["days_since_post"] == day)
            & engagement["video_id"].isin(video_ids_in_scope),
            ["video_id", "play_count"],
        ]
        .copy()
        .reset_index(drop=True)
    )
    eng_day["target"] = np.log1p(eng_day["play_count"].astype(float))

    if mode == "absolute":
        return eng_day[["video_id", "target"]]

    # --- relative: subtract per-creator median computed on train only ---
    train_ids_set: frozenset[str] = frozenset(train_video_ids)  # type: ignore[arg-type]
    train_eng = eng_day[eng_day["video_id"].isin(train_ids_set)].merge(
        videos[["video_id", "author_id"]], on="video_id", how="inner"
    )
    creator_medians: pd.Series = train_eng.groupby("author_id")["target"].median()
    # Fallback for any creator that has no training video at this day (rare edge case)
    global_fallback: float = float(train_eng["target"].median())

    eng_day = eng_day.merge(videos[["video_id", "author_id"]], on="video_id", how="inner")
    eng_day["creator_median"] = eng_day["author_id"].map(creator_medians).fillna(global_fallback)
    eng_day["target"] = eng_day["target"] - eng_day["creator_median"]

    return eng_day[["video_id", "target"]].reset_index(drop=True)


def add_targets(
    df: pd.DataFrame, engagement: pd.DataFrame, day: int = 14, roll: dict | None = None
) -> pd.DataFrame:
    """Add ``target_abs``, ``target_rel`` and ``creator_baseline`` to a split table.

    ``df`` needs ``video_id``, ``author_id`` and ``split``. The relative target uses
    creator medians from the train split only. ``creator_baseline`` is that median, so
    ``target_abs = creator_baseline + target_rel``. The rolling target
    (:func:`add_rolling_target`, keyword arguments ``roll``) is added as well when
    ``df`` has ``create_time``.
    """
    train_ids = set(df.loc[df["split"].eq("train"), "video_id"])
    abs_t = build_target(engagement, df, day=day, mode="absolute")
    rel_t = build_target(engagement, df, day=day, mode="relative", train_video_ids=train_ids)
    abs_t = abs_t.drop_duplicates("video_id").set_index("video_id")["target"]
    rel_t = rel_t.drop_duplicates("video_id").set_index("video_id")["target"]

    out = df.copy()
    out["target_abs"] = out["video_id"].map(abs_t)
    out["target_rel"] = out["video_id"].map(rel_t)
    out["creator_baseline"] = out["target_abs"] - out["target_rel"]
    if "create_time" in out.columns:
        out = add_rolling_target(out, **(roll or {}))
    return out


# ------------------------------------------------------------------ #
# Rolling target (plan step 3)                                         #
# ------------------------------------------------------------------ #

ROLL_N = 10
ROLL_MIN_KNOWN = 5
ROLL_LAG_DAYS = 14
ROLL_EXCLUDED = "roll_fewer_than_min_known"


def rolling_baseline(
    df: pd.DataFrame,
    n: int = ROLL_N,
    min_known: int = ROLL_MIN_KNOWN,
    lag_days: int = ROLL_LAG_DAYS,
    target_col: str = "target_abs",
    author_col: str = "author_id",
    time_col: str = "create_dt",
) -> pd.DataFrame:
    """Median ``target_col`` of the creator's last ``n`` *known* videos, per video.

    A video ``j`` is known at the publish time of video ``i`` (same creator) when
    ``t_j <= t_i - lag_days``: its day-14 outcome has been observed by then. Known
    videos come from any part of ``df`` (train, embargo or test), as they would in
    production. Videos without ``target_col`` are never used.

    Returns, aligned with ``df.index``: ``roll_n_known`` (all known videos, not capped
    at ``n``) and ``roll_baseline`` (NaN when ``roll_n_known < min_known``).
    """
    t = df[time_col]
    if not pd.api.types.is_datetime64_any_dtype(t):
        from creator_analytics.features import to_datetime_any

        t = to_datetime_any(t)
    lag = pd.Timedelta(days=lag_days)
    n_known = np.zeros(len(df), dtype=np.int64)
    base = np.full(len(df), np.nan)
    pos_of = pd.Series(np.arange(len(df)), index=df.index)

    hist = df.loc[df[target_col].notna(), [author_col, target_col]].assign(_t=t)
    hist_by_author = {
        a: g.sort_values("_t", kind="stable") for a, g in hist.groupby(author_col, sort=False)
    }
    for author, idx in df.groupby(author_col, sort=False).groups.items():
        h = hist_by_author.get(author)
        if h is None or h.empty:
            continue
        # k = number of known videos = count of t_j <= t_i - lag
        k = np.searchsorted(h["_t"].to_numpy(), (t.loc[idx] - lag).to_numpy(), side="right")
        med = h[target_col].reset_index(drop=True).rolling(n, min_periods=1).median().to_numpy()
        rows = pos_of.loc[idx].to_numpy()
        n_known[rows] = k
        ok = k >= min_known
        base[rows[ok]] = med[k[ok] - 1]
    return pd.DataFrame({"roll_n_known": n_known, "roll_baseline": base}, index=df.index)


def add_rolling_target(
    df: pd.DataFrame,
    n: int = ROLL_N,
    min_known: int = ROLL_MIN_KNOWN,
    lag_days: int = ROLL_LAG_DAYS,
    time_col: str = "create_time",
) -> pd.DataFrame:
    """Add ``target_roll = target_abs − roll_baseline`` (see :func:`rolling_baseline`).

    Also adds ``roll_baseline``, ``roll_n_known`` and ``roll_exclude_reason``
    (``"roll_fewer_than_min_known"`` when fewer than ``min_known`` videos were known;
    empty otherwise). Excluded videos keep the row with ``target_roll = NaN``.
    """
    out = df.copy()
    roll = rolling_baseline(out, n=n, min_known=min_known, lag_days=lag_days, time_col=time_col)
    out["roll_n_known"] = roll["roll_n_known"]
    out["roll_baseline"] = roll["roll_baseline"]
    out["target_roll"] = out["target_abs"] - out["roll_baseline"]
    out["roll_exclude_reason"] = np.where(
        out["target_abs"].notna() & out["roll_baseline"].isna(), ROLL_EXCLUDED, ""
    )
    return out


TARGET_COLUMNS = {"rel": "target_rel", "roll": "target_roll"}
BASELINE_COLUMNS = {"rel": "creator_baseline", "roll": "roll_baseline"}


def target_method(config: dict) -> str:
    method = (config.get("target") or {}).get("method", "rel")
    if method not in TARGET_COLUMNS:
        raise ValueError(f"target.method must be one of {sorted(TARGET_COLUMNS)}, got {method!r}")
    return method


def target_column(config: dict) -> str:
    """``target_rel`` or ``target_roll``, from ``target.method`` in the config."""
    return TARGET_COLUMNS[target_method(config)]
