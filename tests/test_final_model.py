"""Tests for the final model, the test evaluation and SHAP (notebook 17)."""

import numpy as np
import pandas as pd
import pytest

from creator_analytics import final_model as fm
from creator_analytics.models import FoldData


def _fold_and_rows(n_creators=25, n_tr=40, n_te=10, seed=0):
    """Synthetic train → test fold: ``f1`` drives the target, ``trend_x`` has a
    creator-specific slope (sign ±1), the rest is noise."""
    rng = np.random.default_rng(seed)
    parts = []
    for c in range(n_creators):
        slope = rng.choice([-0.8, 0.8])
        level = rng.normal(5, 1)
        for split, n in (("train", n_tr), ("test", n_te)):
            f1, f2, tx = rng.normal(size=(3, n))
            parts.append(
                pd.DataFrame(
                    {
                        "author_id": f"c{c}",
                        "split": split,
                        "f1": f1,
                        "f2": f2,
                        "hashtag_d1_med_log": tx,
                        "emotion_joy": rng.uniform(size=n),
                        "target_abs": level + f1 + slope * tx + rng.normal(0, 0.5, n),
                    }
                )
            )
    df = pd.concat(parts, ignore_index=True)
    df = pd.concat([df[df["split"].eq("train")], df[df["split"].eq("test")]], ignore_index=True)
    df["video_id"] = np.arange(len(df))
    med = df[df["split"].eq("train")].groupby("author_id")["target_abs"].median()
    df["creator_baseline"] = df["author_id"].map(med)
    df["known_med10"] = df["creator_baseline"]  # A3 = 0
    feats = ["f1", "f2", "hashtag_d1_med_log", "emotion_joy"]
    tr = np.flatnonzero(df["split"].eq("train"))
    te = np.flatnonzero(df["split"].eq("test"))
    X = df[feats].astype("float32")
    X.iloc[3, 1] = np.nan  # a missing value: imputed inside the pipeline
    fold = FoldData(
        X.iloc[tr].reset_index(drop=True),
        X.iloc[te].reset_index(drop=True),
        tr,
        te,
        {"base": ["f1", "f2"], "trends": ["hashtag_d1_med_log"], "emotions": ["emotion_joy"]},
    )
    rows = df[["video_id", "author_id", "target_abs", "known_med10", "creator_baseline", "split"]]
    return fold, rows


@pytest.fixture(scope="module")
def model():
    fold, rows = _fold_and_rows()
    cfg = {
        "seed": 0,
        "fe_eval": {"rf_params": {"n_estimators": 40, "min_samples_leaf": 3, "max_features": 0.5}},
    }
    orig = fm.final_fold
    fm.final_fold = lambda config, base, base_groups, groups: (fold, rows)
    try:
        return fm.fit_final(cfg, None, None, ["trends", "emotions"])
    finally:
        fm.final_fold = orig


def test_final_model_uses_global_features_only_and_test_as_val(model):
    assert model.features == ["f1", "f2"]
    assert model.meta["groups"]["trends"] == ["hashtag_d1_med_log"]
    assert list(model.X_test.columns) == ["f1", "f2"]
    va = model.frame["role"].eq("val")
    assert va.sum() == len(model.X_test) == 25 * 10
    # test target = target_abs minus the creator's train median (= target_rel)
    r = model.rows
    np.testing.assert_allclose(
        model.frame.loc[va, "y"],
        (r["target_abs"] - r["creator_baseline"])[va.to_numpy()],
        atol=1e-6,
    )


def test_test_metrics_rows_and_personal_slopes_help(model):
    summary, full = fm.test_metrics(model, {"+trends": 10.0}, n_shuffles=2, seed=0)
    for v in [
        "A1_zero",
        "A3_recent_median",
        "global_RF",
        "global_RF+offset",
        "global_RF+offset+trends",
    ]:
        assert v in summary.index
    assert summary.loc["global_RF", "rmse"] < summary.loc["A1_zero", "rmse"]
    t = summary.loc["global_RF+offset+trends"]
    assert t["alpha"] == 10.0
    assert t["rmse"] < summary.loc["global_RF+offset", "rmse"] - 0.05
    assert t["rmse"] < t["rmse_shuffled"]
    assert summary["n_test"].iloc[0] == 250


def test_shap_is_additive_and_cached(model, tmp_path):
    X = model.X_test.iloc[:30]
    calls = []
    sv, base, err = fm.compute_shap(
        model.pipe, X, chunk_size=8, n_jobs=1, cache_dir=tmp_path, on_chunk=calls.append
    )
    assert sv.shape == X.shape and list(sv.columns) == list(X.columns)
    assert err < 1e-3
    np.testing.assert_allclose(base + sv.sum(axis=1), model.pipe.predict(X.to_numpy()), atol=1e-3)
    assert len(calls) == 4
    sv2, _, _ = fm.compute_shap(
        model.pipe, X, chunk_size=8, n_jobs=1, cache_dir=tmp_path, on_chunk=calls.append
    )
    assert len(calls) == 4  # everything came from the cache
    np.testing.assert_allclose(sv.to_numpy(), sv2.to_numpy())
    with pytest.raises(RuntimeError):
        fm.compute_shap(model.pipe, X.iloc[:10], chunk_size=8, n_jobs=1, cache_dir=tmp_path)
    imp = fm.global_importance(sv, X)
    assert imp.loc[0, "feature"] == "f1" and imp.loc[0, "direction"] > 0.5
    prof = fm.creator_profile(sv, pd.Series(["c0"] * 10 + ["c1"] * 20), "c0", imp, top_n=2)
    assert len(prof) == 2 and set(prof["n_videos"]) == {10}


def test_focus_and_sample():
    authors = pd.Series(["a"] * 30 + ["b"] * 12 + ["c"] * 5 + [f"x{i}" for i in range(100)])
    rel = pd.DataFrame({"author_id": ["c", "b", "b"], "reliable": [True, True, True]})
    f = fm.focus_creators(rel, authors, n=2, min_test=10)
    assert f == ["b", "a"]  # c has too few test videos
    pos = fm.shap_sample(authors, n_rows=60, focus=f, max_per_focus=20, seed=0)
    assert len(pos) == 60 and len(set(pos)) == 60
    assert (authors.iloc[pos] == "b").sum() == 12 and (authors.iloc[pos] == "a").sum() == 20
