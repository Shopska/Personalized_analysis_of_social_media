"""Plan step 6, group ``trends``: how popular a video's sound and hashtags were just
before it was published.

Everything is counted over the full raw ``videos`` table (all creators, as
:func:`creator_analytics.features.sound_history` does) and uses only earlier videos:

- ``hashtag_uses_7d_max_log`` / ``hashtag_uses_7d_mean_log``: for each of the video's
  hashtags, the number of videos that used it in the ``window_days`` before the publish
  time (strictly earlier); max / mean over the video's hashtags, log1p. 0 without hashtags.
- ``sound_age_days_log``: days since the sound's first use in the data (0 for the first
  use), log1p. The data window has a start, so sounds that existed before it look young.
- ``sound_d1_med_log`` / ``hashtag_d1_med_log``: median ``log1p(views on day 1)`` of the
  last ``recent_n`` earlier videos with the same sound / hashtag (mean over the video's
  hashtags with enough history). An earlier video counts only once its day-1 views are
  known: ``t_j + d1_known_lag_days <= t_i``. With ``exclude_own_videos`` the creator's
  own videos are left out, so the feature measures the trend and not the creator's
  recent form (notebook 11: form features hurt the global model). NaN with fewer than
  ``min_n`` such videos.

Day-1 views come from ``engagement_daily``. They are the only engagement values used as
features, and only for *other, earlier* videos, never for the video itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUP = "trends"
FEATURES = [
    "hashtag_uses_7d_max_log",
    "hashtag_uses_7d_mean_log",
    "sound_age_days_log",
    "sound_d1_med_log",
    "hashtag_d1_med_log",
]
DEFAULTS = {
    "window_days": 7,
    "d1_day": 1,
    "d1_known_lag_days": 2,
    "recent_n": 50,
    "min_n": 3,
    "exclude_own_videos": True,
}


def feature_names(window_days: int = 7) -> list[str]:
    w = f"{window_days}d"
    return [f.replace("7d", w) for f in FEATURES]


def _seconds(t: pd.Series) -> np.ndarray:
    return ((t - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(dtype="float64")


def str_keys(s: pd.Series) -> np.ndarray:
    """Keys as a numpy array of ``str``; missing values become ``""``.

    ``astype(str)`` is not enough: in pandas 3 it keeps NaN, and numpy cannot sort or
    search an array that mixes ``str`` and ``float``.
    """
    return np.array(["" if pd.isna(v) else str(v) for v in s], dtype=object)


def day1_log_views(engagement: pd.DataFrame, day: int = 1) -> pd.Series:
    """``log1p(play_count)`` on ``days_since_post == day``, indexed by ``video_id``."""
    e = engagement.loc[engagement["days_since_post"].eq(day), ["video_id", "play_count"]]
    e = e.drop_duplicates("video_id", keep="last")
    return pd.Series(
        np.log1p(e["play_count"].astype(float).clip(lower=0)).to_numpy(), e["video_id"]
    )


def video_events(all_videos: pd.DataFrame) -> pd.DataFrame:
    """``video_id, author_id, music_id, t`` (unix seconds) for every raw video with a time."""
    from creator_analytics.features import to_datetime_any

    ev = all_videos[["video_id", "author_id", "music_id"]].copy()
    ev["t"] = _seconds(to_datetime_any(all_videos["create_time"]))
    return ev.dropna(subset=["t"]).drop_duplicates("video_id").reset_index(drop=True)


def hashtag_events(all_videos: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per (video, distinct hashtag): ``video_id, author_id, tag, t``."""
    from creator_analytics.features import hashtag_names

    tags = all_videos.set_index("video_id")["hashtags"].apply(
        lambda c: sorted(set(hashtag_names(c)))
    )
    ht = events.assign(tag=events["video_id"].map(tags)).explode("tag")
    return ht.dropna(subset=["tag"]).reset_index(drop=True)


def window_counts(
    keys: np.ndarray, t: np.ndarray, q_keys: np.ndarray, q_t: np.ndarray, days: float
) -> np.ndarray:
    """For each query, rows with the same key and ``q_t - days <= t < q_t``."""
    codes, uniq = pd.factorize(pd.Series(keys, dtype=object))
    q_codes = pd.Index(uniq).get_indexer(pd.Series(q_keys, dtype=object))
    scale = np.int64(10**10)  # unix seconds < 1e10, so code * scale + t keeps keys apart
    packed = np.sort(codes.astype(np.int64) * scale + np.floor(t).astype(np.int64))
    q_base = q_codes.astype(np.int64) * scale
    q_sec = np.floor(np.nan_to_num(q_t)).astype(np.int64)  # whole seconds, like the data
    hi = np.searchsorted(packed, q_base + q_sec, side="left")  # strictly earlier
    lo = np.searchsorted(packed, q_base + q_sec - int(days * 86_400), side="left")
    return np.where((q_codes >= 0) & ~np.isnan(q_t), hi - lo, 0)


def first_use(keys: np.ndarray, t: np.ndarray, q_keys: np.ndarray) -> np.ndarray:
    """Earliest ``t`` of each query key (NaN for keys never seen)."""
    first = pd.Series(t).groupby(keys).min()
    return pd.Series(q_keys).map(first).to_numpy(dtype="float64")


def past_known_median(
    keys: np.ndarray,
    avail: np.ndarray,
    authors: np.ndarray,
    values: np.ndarray,
    q_keys: np.ndarray,
    q_t: np.ndarray,
    q_authors: np.ndarray,
    recent_n: int = 50,
    min_n: int = 3,
    exclude_own: bool = True,
) -> np.ndarray:
    """Median of ``values`` of the last ``recent_n`` rows with the query's key whose
    ``avail`` time is ``<= q_t`` (and, with ``exclude_own``, another author).

    NaN when fewer than ``min_n`` rows qualify. Rows with a NaN value are skipped.
    """
    ok = ~np.isnan(values) & ~np.isnan(avail)
    keys, avail, authors, values = keys[ok], avail[ok], authors[ok], values[ok]
    order = np.lexsort((avail, keys))
    keys, avail, authors, values = keys[order], avail[order], authors[order], values[order]
    out = np.full(len(q_keys), np.nan)
    starts = np.searchsorted(keys, q_keys, side="left")
    ends = np.searchsorted(keys, q_keys, side="right")
    for i in range(len(q_keys)):
        s, e = starts[i], ends[i]
        if s == e or np.isnan(q_t[i]):
            continue
        hi = s + np.searchsorted(avail[s:e], q_t[i], side="right")
        if hi - s < min_n:
            continue
        # look back far enough to find recent_n rows of other authors (widen if needed)
        span = recent_n * 3
        while True:
            lo = max(s, hi - span)
            vals = values[lo:hi]
            if exclude_own:
                vals = vals[authors[lo:hi] != q_authors[i]]
            if len(vals) >= recent_n or lo == s:
                break
            span *= 4
        vals = vals[-recent_n:]
        if len(vals) >= min_n:
            out[i] = float(np.median(vals))
    return out


def trend_features(
    df: pd.DataFrame,
    all_videos: pd.DataFrame,
    engagement: pd.DataFrame | None,
    window_days: int = 7,
    d1_day: int = 1,
    d1_known_lag_days: float = 2,
    recent_n: int = 50,
    min_n: int = 3,
    exclude_own_videos: bool = True,
) -> pd.DataFrame:
    """Trend features for the videos in ``df`` (aligned with ``df.index``).

    ``df`` needs ``video_id`` and ``author_id``; times, sounds and hashtags are taken
    from ``all_videos``. Without ``engagement`` the two day-1 medians are NaN.
    """
    names = feature_names(window_days)
    ev = video_events(all_videos)
    ht = hashtag_events(all_videos, ev)
    q = df[["video_id"]].merge(ev, on="video_id", how="left")
    q.index = df.index
    out = pd.DataFrame(index=df.index, columns=names, dtype=float)

    # hashtag usage in the window before publishing
    q_ht = ht[ht["video_id"].isin(set(df["video_id"]))]
    if len(q_ht):
        cnt = window_counts(
            str_keys(ht["tag"]),
            ht["t"].to_numpy(),
            str_keys(q_ht["tag"]),
            q_ht["t"].to_numpy(),
            window_days,
        )
        per_video = pd.DataFrame({"video_id": q_ht["video_id"].to_numpy(), "c": np.log1p(cnt)})
        agg = per_video.groupby("video_id")["c"].agg(["max", "mean"])
        out[names[0]] = df["video_id"].map(agg["max"]).fillna(0.0).to_numpy()
        out[names[1]] = df["video_id"].map(agg["mean"]).fillna(0.0).to_numpy()
    else:
        out[names[0]] = 0.0
        out[names[1]] = 0.0

    # sound age
    has_m = ev["music_id"].notna()
    m_keys = str_keys(ev.loc[has_m, "music_id"])
    first = first_use(m_keys, ev.loc[has_m, "t"].to_numpy(), str_keys(q["music_id"]))
    age_days = (q["t"].to_numpy() - first) / 86_400
    age_days = np.where(q["music_id"].isna(), np.nan, np.clip(age_days, 0, None))
    out[names[2]] = np.log1p(age_days)

    if engagement is None:
        return out
    d1 = day1_log_views(engagement, d1_day)
    lag = d1_known_lag_days * 86_400
    kw = {"recent_n": recent_n, "min_n": min_n, "exclude_own": exclude_own_videos}

    snd = ev.loc[has_m]
    out[names[3]] = past_known_median(
        m_keys,
        snd["t"].to_numpy() + lag,
        str_keys(snd["author_id"]),
        snd["video_id"].map(d1).to_numpy(dtype="float64"),
        str_keys(q["music_id"]),
        q["t"].to_numpy(),
        str_keys(q["author_id"]),
        **kw,
    )
    if len(q_ht):
        med = past_known_median(
            str_keys(ht["tag"]),
            ht["t"].to_numpy() + lag,
            str_keys(ht["author_id"]),
            ht["video_id"].map(d1).to_numpy(dtype="float64"),
            str_keys(q_ht["tag"]),
            q_ht["t"].to_numpy(),
            str_keys(q_ht["author_id"]),
            **kw,
        )
        per_video = pd.Series(med).groupby(q_ht["video_id"].to_numpy()).mean()
        out[names[4]] = df["video_id"].map(per_video).to_numpy(dtype="float64")
    return out


def add_trend_features(
    df: pd.DataFrame,
    all_videos: pd.DataFrame | None = None,
    engagement: pd.DataFrame | None = None,
    **params,
) -> tuple[pd.DataFrame, list[str]]:
    """Add the ``trends`` group (fit-free, past-only). ``all_videos`` defaults to ``df``."""
    out = df.copy()
    feats = trend_features(out, df if all_videos is None else all_videos, engagement, **params)
    for c in feats.columns:
        out[c] = feats[c].astype(float)
    return out, list(feats.columns)


__all__ = [
    "DEFAULTS",
    "FEATURES",
    "GROUP",
    "add_trend_features",
    "day1_log_views",
    "past_known_median",
    "trend_features",
    "window_counts",
]
