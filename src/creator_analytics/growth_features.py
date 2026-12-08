"""Plan step 6, group ``follower_growth``: account momentum from ``creator_daily``.

All values come from snapshots that exist *before the publish day*. The anchor is the
same snapshot as :func:`creator_analytics.features.creator_snapshots` uses: the last one
strictly before ``create_day`` (a same-day snapshot can already contain the video's own
early engagement, see notebook 08). The earlier point of each window is the last
snapshot on or before ``anchor_day - k``. Nothing here is fitted on data.

Features (log scale, so a change is relative to the account size):

- ``follower_change_{k}d`` for each ``k`` in ``windows``: ``log1p(followers at the
  anchor) - log1p(followers k days earlier)``. Snapshots are not always daily, so the
  change is rescaled to exactly ``k`` days (``Δ / gap_days * k``) and set to NaN when
  the earlier snapshot is too old (``gap_days > max_gap(k)``).
- ``likes_gain_{w}d_per_video``: likes the account gained in the ``w`` days before the
  anchor, per video on the account: ``log1p(max(Δ total_favorited, 0) / video_count)``,
  rescaled to ``w`` days in the same way.

``follower_growth_7d`` in the ``creator_context`` group is unchanged; it uses a slightly
different anchor (``create_day - 7``), so it is not a duplicate of these.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUP = "follower_growth"
DEFAULT_WINDOWS = (1, 3, 14)
DEFAULT_LIKES_WINDOW = 7


def max_gap_days(k: int) -> int:
    """Largest accepted gap between the two snapshots of a ``k``-day window."""
    return max(2 * k, k + 2)


def feature_names(windows=DEFAULT_WINDOWS, likes_window: int = DEFAULT_LIKES_WINDOW) -> list[str]:
    return [f"follower_change_{k}d" for k in windows] + [f"likes_gain_{likes_window}d_per_video"]


def _snapshots(creator_daily: pd.DataFrame) -> pd.DataFrame:
    snaps = creator_daily[
        ["author_id", "date", "follower_count", "total_favorited", "video_count"]
    ].copy()
    snaps["snap_day"] = pd.to_datetime(snaps["date"], errors="coerce").dt.normalize()
    snaps = snaps.dropna(subset=["snap_day"])
    # one snapshot per creator and day (the last row wins if the table has duplicates)
    snaps = snaps.drop_duplicates(["author_id", "snap_day"], keep="last")
    return snaps.drop(columns="date").sort_values("snap_day").reset_index(drop=True)


def _asof(left: pd.DataFrame, snaps: pd.DataFrame, on: str, strict: bool) -> pd.DataFrame:
    """For each row of ``left``, the creator's last snapshot on/before ``left[on]``."""
    ok = left[on].notna()
    merged = pd.merge_asof(
        left.loc[ok].reset_index().sort_values(on),
        snaps,
        left_on=on,
        right_on="snap_day",
        by="author_id",
        direction="backward",
        allow_exact_matches=not strict,
    ).set_index("index")
    return merged.reindex(left.index)


def growth_features(
    df: pd.DataFrame,
    creator_daily: pd.DataFrame,
    windows=DEFAULT_WINDOWS,
    likes_window: int = DEFAULT_LIKES_WINDOW,
) -> pd.DataFrame:
    """Momentum features aligned with ``df.index`` (needs ``author_id``, ``create_day``).

    Also returns the helper columns ``growth_anchor_day`` and ``growth_from_day_<k>``
    (dates of the snapshots used), so tests and audits can check the time rule.
    """
    snaps = _snapshots(creator_daily)
    keys = df[["author_id"]].copy()
    keys["create_day"] = pd.to_datetime(df["create_day"]).dt.normalize()
    anchor = _asof(keys, snaps, "create_day", strict=True)

    out = pd.DataFrame(index=df.index)
    out["growth_anchor_day"] = anchor["snap_day"]
    keys["anchor_day"] = anchor["snap_day"]
    f_now = np.log1p(anchor["follower_count"].clip(lower=0))

    for k in sorted(set(windows) | {likes_window}):
        lookup = keys[["author_id"]].assign(lookup_day=keys["anchor_day"] - pd.Timedelta(days=k))
        prev = _asof(lookup, snaps, "lookup_day", strict=False)
        gap = (keys["anchor_day"] - prev["snap_day"]).dt.days
        ok = gap.gt(0) & gap.le(max_gap_days(k))
        scale = k / gap.where(ok)
        if k in windows:
            out[f"growth_from_day_{k}"] = prev["snap_day"].where(ok)
            delta = f_now - np.log1p(prev["follower_count"].clip(lower=0))
            out[f"follower_change_{k}d"] = delta * scale
        if k == likes_window:
            gain = (anchor["total_favorited"] - prev["total_favorited"]).clip(lower=0) * scale
            per_video = gain / anchor["video_count"].clip(lower=1)
            out[f"likes_gain_{k}d_per_video"] = np.log1p(per_video)
    return out


def add_follower_growth_features(
    df: pd.DataFrame,
    creator_daily: pd.DataFrame,
    windows=DEFAULT_WINDOWS,
    likes_window: int = DEFAULT_LIKES_WINDOW,
) -> tuple[pd.DataFrame, list[str]]:
    """Add the ``follower_growth`` group to ``df`` (fit-free, past-only)."""
    out = df.copy()
    feats = growth_features(out, creator_daily, windows, likes_window)
    names = feature_names(windows, likes_window)
    for c in names + ["growth_anchor_day"]:
        out[c] = feats[c]
    return out, names
