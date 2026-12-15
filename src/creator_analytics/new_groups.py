"""Plan step 6: the three new feature groups and their config switches.

``config.new_groups.<group>.enabled`` decides whether a group is built into the base
table (``python -m creator_analytics build``). Whether it is also in the main feature
set is decided, like for every other group, by ``features.exclude_groups``: the groups
stay excluded until notebook 13 shows that they help in every CV fold.

All three groups are fit-free and past-only (see each module), so they belong to
:func:`creator_analytics.features.build_base_table`. The fitted steps that touch them
(imputation, redundancy filter) run in :func:`features.fit_transform_features` and are
therefore refitted inside every CV fold (:func:`features.fold_feature_frames`).
"""

from __future__ import annotations

import logging

import pandas as pd

from creator_analytics import growth_features, hooks, trend_features

logger = logging.getLogger(__name__)

GROUPS = (growth_features.GROUP, trend_features.GROUP, hooks.GROUP)


def enabled_groups(new_groups_cfg: dict | None) -> list[str]:
    cfg = new_groups_cfg or {}
    unknown = sorted(set(cfg) - set(GROUPS))
    if unknown:
        raise KeyError(f"Unknown new_groups {unknown}; known: {list(GROUPS)}")
    return [g for g in GROUPS if (cfg.get(g) or {}).get("enabled", False)]


def add_new_groups(
    df: pd.DataFrame,
    new_groups_cfg: dict | None,
    creator_daily: pd.DataFrame,
    all_videos: pd.DataFrame | None = None,
    engagement: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Add every enabled step-6 group to ``df``; returns the table and ``{group: cols}``."""
    cfg = new_groups_cfg or {}
    out, groups = df, {}
    for g in enabled_groups(cfg):
        c = dict(cfg[g])
        c.pop("enabled", None)
        if g == growth_features.GROUP:
            out, groups[g] = growth_features.add_follower_growth_features(
                out,
                creator_daily,
                windows=tuple(c.get("windows", growth_features.DEFAULT_WINDOWS)),
                likes_window=c.get("likes_window", growth_features.DEFAULT_LIKES_WINDOW),
            )
        elif g == trend_features.GROUP:
            if engagement is None:
                logger.warning("trends: no engagement table, the day-1 medians will be NaN")
            params = {k: c[k] for k in trend_features.DEFAULTS if k in c}
            out, groups[g] = trend_features.add_trend_features(
                out, all_videos, engagement, **params
            )
        elif g == hooks.GROUP:
            cats = c.get("categories", hooks.CATEGORIES)
            labels = hooks.load_labels(c.get("labels_path", "data/interim/hook_labels.parquet"))
            out, groups[g] = hooks.add_hook_features(out, labels, cats)
            missing = out[groups[g][0]].isna().mean()
            if missing > 0.01:
                logger.warning("hooks: %.1f%% of videos have no hook label", 100 * missing)
        logger.info("Step-6 group %s: %d features", g, len(groups[g]))
    return out, groups
