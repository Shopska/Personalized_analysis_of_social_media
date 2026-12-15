"""Plan step 6 groups: follower_growth, trends, hooks.

Leakage tests shift ``avail_day`` — the day a piece of data becomes known (a creator
snapshot's date, an earlier video's day-1 views at ``t_j + lag``) — around a video's
publish time and check that only data known before publishing changes the features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creator_analytics import fe_eval, growth_features, hooks, trend_features
from creator_analytics.features import build_base_table, fold_feature_frames
from creator_analytics.models import FoldData, make_chrono_cv_splits
from creator_analytics.new_groups import add_new_groups, enabled_groups
from tests.test_fold_features import _raw

DAY = pd.Timedelta(days=1)
PARAMS = {"top_n_hashtags": 3, "rare_min_share": 0.1, "redundancy_threshold": 1.01}
LAG_D1 = 2


def _engagement(videos: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "video_id": videos["video_id"],
            "days_since_post": 1,
            "play_count": rng.integers(10, 100_000, size=len(videos)),
        }
    )


@pytest.fixture(scope="module")
def raw():
    videos, creator_daily = _raw(n_creators=4, per_creator=40, seed=3)
    videos["create_day"] = pd.to_datetime(videos["create_date"])
    return videos, creator_daily, _engagement(videos)


# ── follower_growth ───────────────────────────────────────────────────────────


def _daily_snaps(n_days: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-06-01", periods=n_days)
    keep = rng.random(n_days) > 0.25  # gaps between snapshots
    return pd.DataFrame(
        {
            "author_id": "a",
            "date": days[keep].strftime("%Y-%m-%d"),
            "follower_count": np.cumsum(rng.integers(0, 50, keep.sum())) + 1000.0,
            "total_favorited": np.cumsum(rng.integers(0, 500, keep.sum())) + 10_000.0,
            "video_count": np.arange(keep.sum()) // 3 + 10.0,
        }
    )


def _brute_growth(snaps: pd.DataFrame, create_day: pd.Timestamp, k: int) -> float:
    s = snaps.assign(d=pd.to_datetime(snaps["date"]))
    anchor = s[s["d"] < create_day].tail(1)
    if anchor.empty:
        return np.nan
    a = anchor.iloc[0]
    prev = s[s["d"] <= a["d"] - pd.Timedelta(days=k)].tail(1)
    if prev.empty:
        return np.nan
    p = prev.iloc[0]
    gap = (a["d"] - p["d"]).days
    if gap > growth_features.max_gap_days(k):
        return np.nan
    return (np.log1p(a["follower_count"]) - np.log1p(p["follower_count"])) / gap * k


def test_follower_change_matches_brute_force():
    snaps = _daily_snaps()
    days = pd.date_range("2024-06-02", "2024-07-12")
    df = pd.DataFrame({"video_id": [f"v{i}" for i in range(len(days))], "author_id": "a"})
    df["create_day"] = days
    feats = growth_features.growth_features(df, snaps)
    for k in (1, 3, 14):
        expected = [_brute_growth(snaps, d, k) for d in days]
        np.testing.assert_allclose(feats[f"follower_change_{k}d"], expected, equal_nan=True)
    # the anchor is always strictly before the publish day
    has = feats["growth_anchor_day"].notna()
    assert (feats.loc[has, "growth_anchor_day"] < df.loc[has, "create_day"]).all()


def test_follower_growth_ignores_snapshots_from_the_publish_day_on():
    snaps = _daily_snaps()
    day = pd.Timestamp("2024-06-25")
    df = pd.DataFrame({"video_id": ["v"], "author_id": ["a"], "create_day": [day]})
    before = growth_features.growth_features(df, snaps)
    # snapshots with avail_day >= publish day get absurd values: nothing may change
    late = pd.to_datetime(snaps["date"]) >= day
    bumped = snaps.assign(
        follower_count=np.where(late, 1e9, snaps["follower_count"]),
        total_favorited=np.where(late, 1e12, snaps["total_favorited"]),
    )
    pd.testing.assert_frame_equal(growth_features.growth_features(df, bumped), before)
    # shift the last known snapshot's avail_day onto the publish day: it is no longer used
    last_known = pd.to_datetime(snaps["date"])[~late].idxmax()
    shifted = snaps.copy()
    shifted.loc[last_known, "date"] = day.strftime("%Y-%m-%d")
    after = growth_features.growth_features(df, shifted)
    assert after.loc[0, "growth_anchor_day"] < before.loc[0, "growth_anchor_day"]


def test_likes_gain_per_video_uses_the_known_window():
    snaps = pd.DataFrame(
        {
            "author_id": "a",
            "date": ["2024-06-01", "2024-06-08", "2024-06-09"],
            "follower_count": [100.0, 110.0, 999.0],
            "total_favorited": [1000.0, 1700.0, 9e9],
            "video_count": [10.0, 10.0, 10.0],
        }
    )
    df = pd.DataFrame(
        {"video_id": ["v"], "author_id": ["a"], "create_day": [pd.Timestamp("2024-06-09")]}
    )
    out = growth_features.growth_features(df, snaps)
    assert out.loc[0, "likes_gain_7d_per_video"] == pytest.approx(np.log1p(700 / 10))
    assert out.loc[0, "follower_change_1d"] != out.loc[0, "follower_change_1d"]  # NaN: gap 7


# ── trends ────────────────────────────────────────────────────────────────────


def _events(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = pd.Timestamp("2024-06-01").value // 10**9 + rng.integers(0, 30 * 86_400, n)
    t[:5] = t[5]  # ties
    return pd.DataFrame(
        {
            "key": rng.choice(list("abcde"), n),
            "t": t.astype(float),
            "author": rng.choice(["x", "y", "z"], n),
            "v": rng.normal(5, 2, n),
        }
    )


def test_window_counts_matches_brute_force():
    ev = _events()
    got = trend_features.window_counts(
        ev["key"].to_numpy(), ev["t"].to_numpy(), ev["key"].to_numpy(), ev["t"].to_numpy(), 7
    )
    for i, r in ev.iterrows():
        m = (ev["key"] == r["key"]) & (ev["t"] < r["t"]) & (ev["t"] >= r["t"] - 7 * 86_400)
        assert got[i] == m.sum()


@pytest.mark.parametrize("exclude_own", [True, False])
def test_past_known_median_matches_brute_force(exclude_own):
    ev = _events()
    lag = LAG_D1 * 86_400
    got = trend_features.past_known_median(
        ev["key"].to_numpy(),
        ev["t"].to_numpy() + lag,
        ev["author"].to_numpy(),
        ev["v"].to_numpy(),
        ev["key"].to_numpy(),
        ev["t"].to_numpy(),
        ev["author"].to_numpy(),
        recent_n=5,
        min_n=3,
        exclude_own=exclude_own,
    )
    for i, r in ev.iterrows():
        m = (ev["key"] == r["key"]) & (ev["t"] + lag <= r["t"])
        if exclude_own:
            m &= ev["author"] != r["author"]
        known = ev[m].sort_values("t", kind="stable")["v"]
        want = known.tail(5).median() if len(known) >= 3 else np.nan
        np.testing.assert_allclose(got[i], want, equal_nan=True)


def test_trends_use_only_day1_views_known_before_publishing(raw):
    videos, _, eng = raw
    df = videos[["video_id", "author_id"]]
    params = {"d1_known_lag_days": LAG_D1, "recent_n": 5, "min_n": 1}
    base = trend_features.trend_features(df, videos, eng, **params)
    t = pd.to_datetime(videos["create_time"])
    rng = np.random.default_rng(0)
    checked = 0
    for i in rng.choice(len(videos), 25, replace=False):
        # day-1 views with avail_day = t_j + lag after t_i are changed: no effect on video i
        unknown = (t + pd.Timedelta(days=LAG_D1)) > t.iloc[i]
        eng2 = eng.assign(play_count=np.where(unknown, 10**9, eng["play_count"]))
        got = trend_features.trend_features(df.iloc[[i]], videos, eng2, **params)
        pd.testing.assert_series_equal(got.iloc[0], base.iloc[i], check_names=False)
        # anything published after video i (sound, hashtags, views) changes nothing either
        later = t > t.iloc[i]
        v2 = videos.copy()
        v2.loc[later, "music_id"] = videos.loc[i, "music_id"]
        v2.loc[later, "hashtags"] = pd.Series([videos.loc[i, "hashtags"]] * later.sum()).values
        got2 = trend_features.trend_features(df.iloc[[i]], v2, eng, **params)
        pd.testing.assert_series_equal(got2.iloc[0], base.iloc[i], check_names=False)
        checked += 1
    assert checked == 25
    assert base["sound_d1_med_log"].notna().any() and base["hashtag_d1_med_log"].notna().any()


def test_day1_views_count_from_exactly_the_lag():
    t0 = pd.Timestamp("2024-06-01 10:00")
    videos = pd.DataFrame(
        {
            "video_id": ["j", "i"],
            "author_id": ["other", "me"],
            "music_id": ["m", "m"],
            "create_time": [t0.strftime("%Y-%m-%d %H:%M:%S"), ""],
            "hashtags": [np.array([]), np.array([])],
        }
    )
    eng = pd.DataFrame({"video_id": ["j", "i"], "days_since_post": 1, "play_count": [999, 5]})
    params = {"d1_known_lag_days": LAG_D1, "recent_n": 5, "min_n": 1}
    df = videos[["video_id", "author_id"]].iloc[[1]]
    for shift, known in [
        (pd.Timedelta(days=LAG_D1), True),
        (pd.Timedelta(days=LAG_D1) - pd.Timedelta(seconds=1), False),
    ]:
        v = videos.copy()
        v.loc[1, "create_time"] = (t0 + shift).strftime("%Y-%m-%d %H:%M:%S")
        out = trend_features.trend_features(df, v, eng, **params)
        if known:
            assert out.iloc[0]["sound_d1_med_log"] == pytest.approx(np.log1p(999))
        else:
            assert np.isnan(out.iloc[0]["sound_d1_med_log"])
        assert out.iloc[0]["sound_age_days_log"] == pytest.approx(np.log1p(shift / DAY))


def test_sound_age_is_days_since_first_use(raw):
    videos, _, _ = raw
    out = trend_features.trend_features(videos[["video_id", "author_id"]], videos, None)
    t = pd.to_datetime(videos["create_time"])
    first = t.groupby(videos["music_id"]).transform("min")
    np.testing.assert_allclose(out["sound_age_days_log"], np.log1p((t - first) / DAY))
    assert out["sound_d1_med_log"].isna().all()  # no engagement table given


# ── hooks ─────────────────────────────────────────────────────────────────────


def test_hook_text_takes_the_first_words():
    words = " ".join(f"w{i}" for i in range(30))
    assert hooks.hook_text(words, None, 15) == " ".join(f"w{i}" for i in range(15))
    assert hooks.hook_text(None, "on screen text", 2) == "on screen"
    assert hooks.hook_text("hi there", "look", 15) == "hi there | look"
    assert hooks.hook_text(None, np.nan) == ""


def test_rules_classifier_picks_obvious_hooks():
    probs = hooks.classify_rules(
        [
            "why does nobody talk about this?",
            "this is the best secret trick ever!",
            "yesterday i went to the store and my car broke",
            "stop scrolling and save this for later",
        ]
    )
    assert probs.idxmax(axis=1).tolist()[:4] == [
        "question",
        "bold_claim",
        "story",
        "direct_address",
    ]
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)


def _hook_videos(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pool = [
        "why do cats sleep so much?",
        "the best pasta you will ever make!",
        "yesterday i went to the beach and my dog ran away",
        "stop doing this with your skin",
        "you need to try this",
        None,
    ]
    return pd.DataFrame(
        {
            "video_id": [f"v{i}" for i in range(n)],
            "transcript": rng.choice(pool, n),
            "sticker_text": rng.choice(pool, n),
        }
    )


def test_hook_labels_depend_only_on_the_video_itself(tmp_path):
    vids = _hook_videos()
    labels = hooks.label_hooks(vids, backend="rules").set_index("video_id")
    other = vids.copy()
    other.loc[other.index[100:], "transcript"] = "completely different text?"
    labels2 = hooks.label_hooks(other, backend="rules").set_index("video_id")
    cols = ["hook_category"] + [f"p_{c}" for c in hooks.CATEGORIES]
    pd.testing.assert_frame_equal(labels2.iloc[:100][cols], labels.iloc[:100][cols])
    none = labels["hook_text"].eq("")
    assert (labels.loc[none, "hook_category"] == hooks.NONE).all()
    assert (labels.loc[none, [f"p_{c}" for c in hooks.CATEGORIES]] == 0).all().all()

    # the cache is reused: a second call only classifies the new videos
    cache = tmp_path / "labels.parquet"
    hooks.label_hooks(vids.iloc[:200], backend="rules", cache_path=cache)
    full = hooks.label_hooks(vids, backend="rules", cache_path=cache)
    assert len(full) == len(vids) and full["video_id"].is_unique
    # labelling a subset (or in small chunks) keeps the rest of the cache
    part = hooks.label_hooks(vids.iloc[:50], backend="rules", cache_path=cache, chunk_size=2)
    assert len(part) == 50 and len(pd.read_parquet(cache)) == len(vids)
    chunked = hooks.label_hooks(vids, backend="rules", chunk_size=2).set_index("video_id")
    pd.testing.assert_frame_equal(chunked.loc[labels.index, cols], labels[cols])


def test_review_sample_and_export(tmp_path):
    labels = hooks.label_hooks(_hook_videos(2000), backend="rules")
    sample = hooks.review_sample(labels, n=250)
    assert len(sample) == 250 and sample["video_id"].is_unique
    assert (sample["hook_category"] != hooks.NONE).all()
    assert sample["human_label"].eq("").all()
    out = hooks.export_for_review(sample, tmp_path / "check.csv", n=40)
    assert len(out) == 40 and (tmp_path / "check.csv").exists()
    assert out["hook_category"].nunique() >= 2
    # within each category the uncertain labels are exported first
    for c, g in sample.groupby("hook_category"):
        exported = out[out["hook_category"].eq(c)]
        assert exported["needs_review"].sum() >= min(10, g["needs_review"].sum())
    with pytest.raises(ValueError):
        hooks.export_for_review(sample, tmp_path / "x.csv", n=0)
    reviewed = out.assign(human_label=out["hook_category"])
    reviewed.loc[reviewed.index[:4], "human_label"] = "other"
    agree = hooks.review_agreement(reviewed)
    assert agree["n_reviewed"] == 40
    assert agree["accuracy"] == pytest.approx(36 / 40)


# ── base table, config switches and CV folds ──────────────────────────────────


def _new_groups_cfg(labels_path, hooks_on=True) -> dict:
    return {
        "follower_growth": {"enabled": True, "windows": [1, 3, 14], "likes_window": 7},
        "trends": {"enabled": True, "d1_known_lag_days": LAG_D1, "recent_n": 5, "min_n": 1},
        "hooks": {"enabled": hooks_on, "labels_path": str(labels_path)},
    }


def test_config_switches_turn_groups_on_and_off(raw, tmp_path):
    videos, creator_daily, eng = raw
    path = tmp_path / "hooks.parquet"
    hooks.label_hooks(videos, backend="rules", cache_path=path)
    cfg = _new_groups_cfg(path)
    assert enabled_groups(cfg) == ["follower_growth", "trends", "hooks"]
    cfg["trends"]["enabled"] = False
    out, groups = add_new_groups(videos, cfg, creator_daily, videos, eng)
    assert list(groups) == ["follower_growth", "hooks"]
    assert "sound_age_days_log" not in out
    with pytest.raises(KeyError):
        enabled_groups({"typo": {"enabled": True}})
    with pytest.raises(FileNotFoundError):
        add_new_groups(videos, _new_groups_cfg(tmp_path / "missing.parquet"), creator_daily)


@pytest.fixture(scope="module")
def base_new(raw, tmp_path_factory):
    videos, creator_daily, eng = raw
    path = tmp_path_factory.mktemp("hooks") / "hooks.parquet"
    hooks.label_hooks(videos, backend="rules", cache_path=path)
    vids = videos.drop(columns="create_day")
    return build_base_table(
        vids, creator_daily, all_videos=vids, engagement=eng, new_groups=_new_groups_cfg(path)
    )


def test_base_table_has_the_new_groups(base_new):
    base, groups = base_new
    assert groups["follower_growth"] == growth_features.feature_names()
    assert groups["trends"] == trend_features.FEATURES
    assert groups["hooks"] == hooks.feature_names()
    assert base[groups["trends"]].notna().any().all()


def test_new_groups_are_refitted_inside_each_fold(base_new):
    """Imputation and the redundancy filter on the new columns see the fold's train rows
    only: changing the validation rows' values leaves the train matrix unchanged."""
    base, groups = base_new
    tr, va = make_chrono_cv_splits(
        base["author_id"], base["create_dt"], n_splits=3, val_frac=0.15, embargo_days=14
    )[1]
    X_tr, X_va, sel = fold_feature_frames(base, groups, tr, va, **PARAMS)
    new_cols = [c for g in ("follower_growth", "trends", "hooks") for c in groups[g]]
    assert set(new_cols) <= set(sel.features)

    shifted = base.copy()
    rows = shifted.index[va]
    shifted.loc[rows, new_cols] = np.where(
        shifted.loc[rows, new_cols].isna(), 1e6, shifted.loc[rows, new_cols] * 100 + 7
    )
    X_tr2, X_va2, sel2 = fold_feature_frames(shifted, groups, tr, va, **PARAMS)
    assert sel2.features == sel.features
    pd.testing.assert_frame_equal(X_tr2, X_tr)

    # a NaN in a validation row is filled with the creator's median over the fold's train
    with_nan = base.copy()
    col = "follower_change_14d"
    with_nan.loc[rows, col] = np.nan
    _, X_va3, _ = fold_feature_frames(with_nan, groups, tr, va, **PARAMS)
    fold_med = base.iloc[tr].groupby("author_id")[col].median()
    glob = base.iloc[tr][col].median()
    want = base.iloc[va]["author_id"].map(fold_med).fillna(glob).to_numpy(dtype="float32")
    np.testing.assert_allclose(X_va3[col].to_numpy(), want, rtol=1e-6, equal_nan=True)


def test_run_group_candidates_scores_each_group_against_the_perfold_baseline(base_new, tmp_path):
    base, groups = base_new
    rng = np.random.default_rng(0)
    base = base.assign(
        target_abs=rng.normal(6, 1, len(base)) + base["follower_change_3d"].fillna(0)
    )
    train = base.assign(
        target_rel=base["target_abs"] - base.groupby("author_id")["target_abs"].transform("median")
    )
    main_excl = ["emotions", "form", "drift", "follower_growth", "trends", "hooks"]
    calls = []

    def fold_data_fn(config, tr_df, exclude_groups):
        calls.append(sorted(set(main_excl) - set(exclude_groups)))
        params = {**PARAMS, "exclude_groups": exclude_groups}
        out = []
        for tr, va in make_chrono_cv_splits(
            tr_df["author_id"], tr_df["create_dt"], n_splits=3, val_frac=0.15, embargo_days=14
        ):
            X_tr, X_va, sel = fold_feature_frames(base, groups, tr, va, **params)
            out.append(FoldData(X_tr, X_va, tr, va, sel.groups))
        return out

    cfg = {
        "seed": 1,
        "features": {"exclude_groups": main_excl},
        "fe_eval": {
            "rf_params": {"n_estimators": 5, "min_samples_leaf": 5, "max_features": 0.5},
            "exclude_groups": ["emotions", "cat_dominant_emotion"],
            "exclude_prefixes": ["emotion_", "dominant_emotion"],
            "baseline_path": str(tmp_path / "missing.json"),
            "log_path": str(tmp_path / "log.csv"),
        },
    }
    summary = fe_eval.run_group_candidates(
        cfg, train, ["follower_growth", "trends", "hooks"], fold_data_fn=fold_data_fn
    )
    assert calls[:4] == [[], ["follower_growth"], ["trends"], ["hooks"]]
    base_feats = summary["baseline"]["n_features_per_fold"]
    assert len(base_feats) == 3
    for g in ("follower_growth", "trends", "hooks"):
        c = summary["candidates"][f"+{g}"]
        assert c["verdict"] in {"better", "worse", "mixed"}
        assert all(set(cols) <= set(groups[g]) for cols in c["new_features_per_fold"])
        assert len(c["delta_per_fold"]) == 3
    log = pd.read_csv(tmp_path / "log.csv")
    assert log["name"].iloc[0] == "S0_RF_no_emotions_perfold"
    assert {"+follower_growth", "+trends", "+hooks"} <= set(log["name"])
    assert not any(str(n).startswith(("emotion_", "dominant_emotion")) for n in log["comment"])


def test_trends_handle_missing_sounds_hashtags_and_times(raw):
    """Real data has videos without a sound, without hashtags or without a time; in
    pandas 3 ``astype(str)`` keeps those as NaN, which broke the key search."""
    videos, _, eng = raw
    v = videos.copy()
    v["music_id"] = v["music_id"].astype(object)
    v.loc[v.index[::5], "music_id"] = np.nan
    v.loc[v.index[1::7], "music_id"] = None
    v.loc[v.index[::3], "hashtags"] = None
    extra = v.iloc[[0]].assign(video_id="no_time", create_time=None)
    all_v = pd.concat([v, extra], ignore_index=True)
    df = v[["video_id", "author_id"]]
    out = trend_features.trend_features(df, all_v, eng, recent_n=5, min_n=1)
    no_sound = v["music_id"].isna().to_numpy()
    assert out.loc[no_sound, ["sound_age_days_log", "sound_d1_med_log"]].isna().all().all()
    assert out.loc[~no_sound, "sound_age_days_log"].notna().all()
    assert out["sound_d1_med_log"].notna().any()
    no_tags = v["hashtags"].isna().to_numpy()
    assert (
        (out.loc[no_tags, ["hashtag_uses_7d_max_log", "hashtag_uses_7d_mean_log"]] == 0).all().all()
    )
    assert out.loc[no_tags, "hashtag_d1_med_log"].isna().all()
    # the same videos with a sound keep their values
    ref = trend_features.trend_features(df, v, eng, recent_n=5, min_n=1)
    pd.testing.assert_frame_equal(out, ref)


@pytest.mark.parametrize(
    "deltas, want",
    [
        ([-0.001, -0.002, -0.001, -0.003], "drop"),  # better without it everywhere
        ([0.0, 0.0, 0.0, 0.0], "drop"),  # no effect: simpler model wins
        ([-0.003, 0.001, -0.002, -0.001], "drop"),  # worse in 1 fold, mean < 0
        ([-0.004, 0.001, 0.001, -0.001], "keep"),  # worse in 2 folds
        ([-0.001, 0.004, -0.001, -0.001], "keep"),  # worse in 1 fold but mean > 0
    ],
)
def test_ablation_verdict(deltas, want):
    cmp = fe_eval.compare_folds([1.0] * 4, [1.0 + d for d in deltas])
    assert fe_eval.ablation_verdict(cmp) == want


def test_run_group_ablation_drops_one_group_at_a_time(base_new, tmp_path):
    base, groups = base_new
    rng = np.random.default_rng(0)
    base = base.assign(
        target_abs=rng.normal(6, 1, len(base)) + base["follower_change_3d"].fillna(0)
    )
    train = base.assign(
        target_rel=base["target_abs"] - base.groupby("author_id")["target_abs"].transform("median")
    )
    main_excl = ["emotions", "form", "drift", "follower_growth", "trends", "hooks"]
    calls = []

    def fold_data_fn(config, tr_df, exclude_groups):
        calls.append(sorted(exclude_groups))
        params = {**PARAMS, "exclude_groups": exclude_groups}
        out = []
        for tr, va in make_chrono_cv_splits(
            tr_df["author_id"], tr_df["create_dt"], n_splits=3, val_frac=0.15, embargo_days=14
        ):
            X_tr, X_va, sel = fold_feature_frames(base, groups, tr, va, **params)
            out.append(FoldData(X_tr, X_va, tr, va, sel.groups))
        return out

    cfg = {
        "seed": 1,
        "features": {"exclude_groups": main_excl},
        "fe_eval": {
            "rf_params": {"n_estimators": 5, "min_samples_leaf": 5, "max_features": 0.5},
            "exclude_groups": ["emotions", "cat_dominant_emotion"],
            "exclude_prefixes": ["emotion_", "dominant_emotion"],
            "log_path": str(tmp_path / "log.csv"),
        },
    }
    summary = fe_eval.run_group_ablation(
        cfg,
        train,
        add_groups=["follower_growth"],
        groups=["follower_growth", "timing", "trends"],
        fold_data_fn=fold_data_fn,
    )
    # folds built once, with follower_growth in and the other step-6 groups out
    assert calls == [sorted(g for g in main_excl if g != "follower_growth")]
    assert summary["baseline"]["added_groups"] == ["follower_growth"]
    # trends is not in the baseline, so it is not tried
    singles = [n for n in summary["candidates"] if n.count("-") == 1]
    assert singles == ["-follower_growth", "-timing"]
    for name, g in (("-follower_growth", "follower_growth"), ("-timing", "timing")):
        c = summary["candidates"][name]
        assert c["ablation"] in {"drop", "keep"}
        assert len(c["delta_per_fold"]) == 3
        assert all(set(r) <= set(groups[g]) and r for r in c["removed_features_per_fold"])
    assert set(summary["dropped_groups"]) | set(summary["kept_groups"]) >= {
        "follower_growth",
        "timing",
    }
    if len(summary["dropped_groups"]) > 1:
        assert "-" + "-".join(summary["dropped_groups"]) in summary["candidates"]
    log = pd.read_csv(tmp_path / "log.csv")
    assert log["name"].iloc[0] == "S7_base"
    assert {"-follower_growth", "-timing"} <= set(log["name"])
    assert (log["step"] == 7).all()
