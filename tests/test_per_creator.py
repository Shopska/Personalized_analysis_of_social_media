"""Tests for plan step 8: per-creator corrections on top of the global RF."""

import numpy as np
import pandas as pd
import pytest

from creator_analytics import per_creator as pcr
from creator_analytics.models import FoldData


def _frame(n_creators=120, n_tr=60, n_va=10, seed=0):
    """Synthetic stage-1 output.

    ``g_signal``: the slope differs between creators (sign ±1, mean 0), so the
    effect cancels out globally but is real per creator. ``g_noise``: pure noise.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_creators):
        slope = rng.choice([-0.6, 0.6])
        offset = rng.normal(0, 0.3)
        for role, n in (("train", n_tr), ("val", n_va)):
            x = rng.normal(size=n)
            z = rng.normal(size=n)
            y = offset + slope * x + rng.normal(0, 1, size=n)
            rows.append(
                pd.DataFrame(
                    {
                        "role": role,
                        "author_id": f"c{c}",
                        "y": y,
                        "base": 0.0,
                        "sig": x,
                        "noise": z,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def test_shuffled_null_has_no_signal_and_real_slopes_are_found():
    f = _frame()
    t = pcr.score_fold(f, {"g_signal": ["sig"], "g_noise": ["noise"]}, n_shuffles=2)
    best = t.loc[t.groupby("variant")["rmse"].idxmin()].set_index("variant")
    m0 = best.loc["M0", "rmse"]
    assert best.loc["+g_signal", "rmse"] < m0 - 0.05
    assert best.loc["+g_signal", "share_better_vs_M0"] > 0.7
    # the null and the noise group cannot beat the offset-only model by much
    assert best.loc["+g_signal_shuffled", "rmse"] > m0 - 0.01
    assert best.loc["+g_noise", "rmse"] > m0 - 0.01
    assert "+all" in best.index


def test_offset_is_shrunk_for_small_creators():
    a = np.array(["a"] * 2 + ["b"] * 200)
    r = np.ones(len(a))
    corr = pcr.creator_corrections(
        r, a, None, np.array(["a", "b"]), None, k_offset=5.0
    )[0.0]
    assert corr[0] == pytest.approx(2 / 7)
    assert corr[1] == pytest.approx(200 / 205)


def test_unseen_creator_gets_no_correction_and_nan_features_are_ok():
    a_tr = np.array(["a"] * 10)
    Z = np.random.default_rng(1).normal(size=(10, 2))
    Z[3, 1] = np.nan
    corr = pcr.creator_corrections(
        np.arange(10.0),
        a_tr,
        Z,
        np.array(["a", "zzz"]),
        np.array([[0.0, np.nan], [1.0, 1.0]]),
    )
    for v in corr.values():
        assert np.isfinite(v).all()
        assert v[1] == 0.0


def test_verdicts_on_four_folds():
    tables = []
    for k in range(4):
        t = pcr.score_fold(
            _frame(seed=k),
            {"g_signal": ["sig"], "g_noise": ["noise"]},
            n_shuffles=2,
            seed=k,
        )
        t.insert(0, "fold", k + 1)
        tables.append(t)
    v = pcr.verdicts(pd.concat(tables, ignore_index=True)).set_index("variant")
    assert v.loc["+g_signal", "verdict_all_folds"] == "personal"
    assert v.loc["+g_noise", "verdict_all_folds"] != "personal"
    assert all(e > 0.2 for e in v.loc["+g_signal", "excess_share"])


def test_coefficients_recover_the_creator_slope_sign(tmp_path):
    f = _frame(n_creators=40, n_tr=200)
    f.to_parquet(tmp_path / "f.parquet", index=False)
    (tmp_path / "f.json").write_text('{"groups": {"g_signal": ["sig"]}}')
    c = pcr.coefficients(
        tmp_path / "f.parquet", tmp_path / "f.json", "g_signal", alpha=10.0
    )
    tr = f[f["role"].eq("train")]
    true_sign = tr.groupby("author_id").apply(
        lambda d: np.sign(np.polyfit(d["sig"], d["y"], 1)[0]), include_groups=False
    )
    got = c.set_index("author_id")["coef"].apply(np.sign)
    assert (got == true_sign.loc[got.index]).mean() > 0.95
    assert {"n_train", "offset", "feature"} <= set(c.columns)


# ── stage 1 and the orchestration, with a stub instead of the real fold builder ──


def _train_and_folds(n_creators=30, n=40, seed=0):
    rng = np.random.default_rng(seed)
    a = np.repeat([f"c{i}" for i in range(n_creators)], n)
    t = np.tile(np.arange(n), n_creators)
    X = pd.DataFrame(
        {
            "f1": rng.normal(size=len(a)),
            "f2": rng.normal(size=len(a)),
            "hook_p_question": rng.uniform(size=len(a)),
            "emotion_joy": rng.uniform(size=len(a)),
        }
    ).astype("float32")
    target_abs = 5 + X["f1"] + rng.normal(0, 1, size=len(a))
    train = pd.DataFrame(
        {"author_id": a, "target_abs": target_abs, "video_id": np.arange(len(a))}
    )
    folds = []
    for cut in (24, 28, 32, 36):
        tr, va = np.flatnonzero(t < cut), np.flatnonzero((t >= cut) & (t < cut + 4))
        folds.append(
            FoldData(
                X.iloc[tr],
                X.iloc[va],
                tr,
                va,
                {
                    "base": ["f1", "f2"],
                    "hooks": ["hook_p_question"],
                    "emotions": ["emotion_joy"],
                },
            )
        )
    return train, folds


def test_global_features_exclude_candidate_groups():
    _, folds = _train_and_folds()
    feats, cand = pcr.split_fold_columns(folds[0])
    assert feats == ["f1", "f2"]
    assert cand["hooks"] == ["hook_p_question"] and cand["emotions"] == ["emotion_joy"]
    assert cand["trends"] == [] and cand["form"] == []


def test_oob_residuals_are_not_in_sample():
    train, folds = _train_and_folds()
    frame, _ = pcr.stage1_fold(
        folds[0], 0, train, {"n_estimators": 50, "min_samples_leaf": 1}, seed=0
    )
    tr = frame[frame["role"].eq("train")]
    resid = tr["y"] - tr["base"]
    assert np.isfinite(tr["base"]).all()
    # noise sd is 1: OOB residuals keep most of it, in-sample ones would be far smaller
    assert resid.std() > 0.8


def test_run_caches_folds_and_resumes(tmp_path):
    train, folds = _train_and_folds()
    calls = []

    def fold_data_fn(config, tr, exclude):
        calls.append(list(exclude))
        return list(folds)

    cfg = {
        "seed": 0,
        "cv": {"n_splits": 4},
        "features": {
            "exclude_groups": ["emotions", "hooks", "drift", "follower_growth"]
        },
        "fe_eval": {"rf_params": {"n_estimators": 20, "min_samples_leaf": 3}},
    }
    out = pcr.run(
        cfg, train, cache_dir=tmp_path, fold_data_fn=fold_data_fn, n_shuffles=1
    )
    assert calls == [["drift", "transcript", "hashtags"]]
    assert len(list(tmp_path.glob("fold*.parquet"))) == 4
    v = {r["variant"] for r in out["verdicts"]}
    assert {"+hooks", "+emotions", "+all"} <= v
    # second run: everything cached, the fold builder is not called again
    pcr.run(cfg, train, cache_dir=tmp_path, fold_data_fn=fold_data_fn, n_shuffles=1)
    assert len(calls) == 1


def test_build_exclude_groups_keeps_candidates_and_drops_step7_groups():
    cfg = {
        "features": {
            "exclude_groups": ["emotions", "form", "drift", "hooks", "trends"]
        },
        "per_creator": {"global_drop_groups": ["timing", "transcript", "hashtags"]},
    }
    out = pcr.build_exclude_groups(
        cfg, ["hooks", "trends", "form", "emotions", "timing"]
    )
    assert out == ["drift", "transcript", "hashtags"]
    # timing not a candidate -> dropped from the build like the other step-7 groups
    out = pcr.build_exclude_groups(cfg, ["hooks"])
    assert "timing" in out and "hooks" not in out


def test_reliability_flags_real_slopes_and_not_noise(tmp_path):
    f = _frame(n_creators=60, n_tr=120, n_va=20)
    f.to_parquet(tmp_path / "f.parquet", index=False)
    (tmp_path / "f.json").write_text('{"groups": {"sig": ["sig"], "noise": ["noise"]}}')
    _, s_sig = pcr.reliability(tmp_path / "f.parquet", tmp_path / "f.json", "sig", 10.0)
    _, s_noise = pcr.reliability(
        tmp_path / "f.parquet", tmp_path / "f.json", "noise", 10.0
    )
    assert s_sig["share_pairs_reliable"] > 0.8
    assert s_noise["share_pairs_reliable"] < 0.15
    assert s_noise["share_pairs_reliable_null"] < 0.15
    assert s_sig["val_share_better_with_advice"] > 0.6


def test_business_metrics_perfect_and_random():
    rng = np.random.default_rng(0)
    a = np.repeat(np.arange(50), 20)
    y = rng.normal(size=len(a))
    good = pcr.business_metrics(y, y, a)
    assert good["auc_beats_median"] == pytest.approx(1.0)
    assert good["median_creator_spearman"] == pytest.approx(1.0)
    assert good["top25_hit_rate"] > 0.95
    rnd = pcr.business_metrics(y, rng.normal(size=len(a)), a)
    assert 0.4 < rnd["auc_beats_median"] < 0.6
    assert abs(rnd["top25_hit_rate"] - rnd["base_rate"]) < 0.08


def test_raw_emotion_scores_are_candidates_not_global_features():
    X = pd.DataFrame({"f1": [0.0, 1.0], "joy": [0.1, 0.2], "emotion_entropy": [1.0, 2.0]})
    fold = FoldData(X, X, np.arange(2), np.arange(2), {"base": ["f1"], "emotions": ["joy"]})
    feats, cand = pcr.split_fold_columns(fold, ["emotions"])
    assert feats == ["f1"]
    assert cand["emotions"] == ["joy", "emotion_entropy"]
