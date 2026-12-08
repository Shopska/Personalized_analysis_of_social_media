"""Old target (target_rel) vs rolling target (target_roll), plan step 3 (notebook 12).

1. Exclusions: how many videos / creators the rule "at least 5 known videos" drops,
   by split and by creator size, and whether any creator is left without test videos
   -> ``results/roll_exclusions.csv``.
2. Comparison on ONE set of videos (those that have both targets), with the step-0
   harness: the global RF with ``fe_eval.rf_params`` (fixed n_estimators and seed) on
   the step-0 features (``results/fe_baseline.json``), global preprocessing
   (``features.parquet``), the same 4 chrono CV folds.
   - test: each model is fit on the train rows of the common set; errors are measured
     in log-views, prediction = baseline + predicted target (``creator_baseline`` for
     ``target_rel``, ``roll_baseline`` for ``target_roll``); predict-0 = baseline only;
   - CV: per-fold RMSE of the model and of predicting 0, for both targets.
   -> ``results/target_comparison.csv`` (test), ``results/target_comparison_cv.csv``
      (CV), ``results/target_comparison_creators.parquet`` (per-creator bias).
3. The success criterion of docs/plan.md ("Fixed before running"), checked verbatim:
   median per-creator |bias| on test at least halves vs target_rel, and the model beats
   predicting 0 in 4/4 CV folds.

    python scripts/compare_targets.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from creator_analytics import fe_eval  # noqa: E402
from creator_analytics.config import load_config  # noqa: E402
from creator_analytics.evaluate import compute_metrics, compute_per_creator_metrics  # noqa: E402
from creator_analytics.pipeline import cv_folds_for, load_processed  # noqa: E402
from creator_analytics.targets import BASELINE_COLUMNS, TARGET_COLUMNS  # noqa: E402

SIZE_BINS = [30, 60, 100, 200, 500, np.inf]
SIZE_LABELS = ["30–59", "60–99", "100–199", "200–499", "500+"]


def exclusions(index: pd.DataFrame) -> pd.DataFrame:
    df = index.copy()
    df["excluded"] = df["roll_exclude_reason"].ne("")
    size = df.groupby("author_id")["video_id"].transform("size")
    df["creator_size"] = pd.cut(size, SIZE_BINS, right=False, labels=SIZE_LABELS)
    rows = []
    for split in ["train", "embargo", "test"]:
        part = df[df["split"].eq(split)]
        for label, g in [("all", part), *part.groupby("creator_size", observed=True)]:
            per_creator = g.groupby("author_id")["excluded"].agg(["size", "sum"])
            rows.append(
                {
                    "split": split,
                    "creator_size": label,
                    "creators": len(per_creator),
                    "videos": len(g),
                    "excluded": int(g["excluded"].sum()),
                    "excluded_share": float(g["excluded"].mean()),
                    "creators_with_excluded": int((per_creator["sum"] > 0).sum()),
                    "creators_losing_all": int((per_creator["sum"] == per_creator["size"]).sum()),
                }
            )
    return pd.DataFrame(rows)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats, target, params, seed):
    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(**params, n_jobs=-1, random_state=seed)),
        ]
    )
    pipe.fit(train[feats].to_numpy(), train[target].to_numpy())
    return pipe.predict(test[feats].to_numpy())


def log_view_metrics(y_abs, pred_abs, auth) -> tuple[dict, pd.DataFrame]:
    y_abs, pred_abs = pd.Series(y_abs).reset_index(drop=True), np.asarray(pred_abs)
    auth = pd.Series(auth).reset_index(drop=True)
    m = compute_metrics(y_abs, pred_abs)
    pc = compute_per_creator_metrics(y_abs, pd.Series(pred_abs), auth)
    bias = (y_abs - pred_abs).groupby(auth).mean()
    out = {
        "rmse": m["rmse"],
        "mae": m["mae"],
        "spearman": m["spearman"],
        "median_creator_spearman": float(pc["spearman"].median()),
        "median_abs_bias": float(bias.abs().median()),
        "mean_bias": float(bias.mean()),
    }
    return out, bias.rename("bias")


def bias_noise_floor(y_abs, pred_abs, auth, n_rep: int = 200, seed: int = 0) -> float:
    """Median per-creator |bias| expected with no true bias: the creator's residuals are
    centred and given random signs (same size and spread per creator)."""
    rng = np.random.default_rng(seed)
    r = pd.Series(np.asarray(y_abs) - np.asarray(pred_abs))
    a = pd.Series(np.asarray(auth))
    centred = (r - r.groupby(a).transform("mean")).to_numpy()
    codes = pd.factorize(a)[0]
    n = np.bincount(codes)
    meds = []
    for _ in range(n_rep):
        signs = rng.choice([-1.0, 1.0], size=len(centred))
        meds.append(np.median(np.abs(np.bincount(codes, centred * signs) / n)))
    return float(np.median(meds))


def main() -> None:
    cfg = load_config("config/default.yaml")
    ev, seed = cfg["fe_eval"], cfg["seed"]
    data, spec = load_processed(cfg)

    excl = exclusions(data)
    excl.to_csv("results/roll_exclusions.csv", index=False)
    print(excl[excl["creator_size"].eq("all")].to_string(index=False))

    olia = json.loads(Path(ev["baseline_path"]).read_text(encoding="utf-8"))
    feats, _ = fe_eval.resolve_features(
        spec,
        exclude_groups=[g for g in ev["exclude_groups"] if g in spec["groups"]],
        exclude_features=ev.get("exclude_features", []),
        exclude_prefixes=ev.get("exclude_prefixes", []),
    )
    assert feats == olia["features"], "step-0 features differ from results/fe_baseline.json"
    params = ev["rf_params"]

    common = data["target_roll"].notna() & data["target_rel"].notna()
    train_all = data[data["split"].eq("train")].reset_index(drop=True)
    train = data[data["split"].eq("train") & common].reset_index(drop=True)
    test = data[data["split"].eq("test") & common].reset_index(drop=True)
    print(f"\nCommon set: train {len(train):,} / test {len(test):,} videos")

    # --- CV: same folds as the step-0 baseline; rows without target_roll masked ---
    folds = cv_folds_for(cfg, train_all)
    assert fe_eval.fold_signature(folds) == olia["folds"], "folds differ from Olia's"
    masked = train_all.copy()
    masked.loc[masked["target_roll"].isna(), "target_rel"] = np.nan  # same rows for both
    cv_rows = []
    for method, target in TARGET_COLUMNS.items():
        t0 = time.time()
        res = fe_eval.cv_per_fold(masked, feats, folds, params, seed=seed, target=target)
        res.insert(0, "target", method)
        cv_rows.append(res)
        print(
            f"CV {method:4s}: RMSE {res['rmse'].round(4).tolist()} vs predict-0 "
            f"{res['rmse_zero'].round(4).tolist()}  ({time.time() - t0:.0f}s)"
        )
    cv = pd.concat(cv_rows, ignore_index=True)
    cv.to_csv("results/target_comparison_cv.csv", index=False)

    # --- test, errors in log-views ---
    rows, biases = [], []
    for method, target in TARGET_COLUMNS.items():
        # creator_baseline is stored as target_abs − target_rel: round away the 1e-15 noise,
        # otherwise a constant per-creator baseline gets a spurious within-creator Spearman
        base = test[BASELINE_COLUMNS[method]].to_numpy().round(9)
        t0 = time.time()
        pred = fit_predict(train, test, feats, target, params, seed)
        for model, p_abs in [("S0_RF", base + pred), ("predict_0", base)]:
            m, bias = log_view_metrics(test["target_abs"], p_abs, test["author_id"])
            m_target, _ = log_view_metrics(test[target], p_abs - base, test["author_id"])
            m["median_abs_bias_noise"] = bias_noise_floor(
                test["target_abs"], p_abs, test["author_id"]
            )
            rows.append(
                {
                    "target": method,
                    "model": model,
                    **m,
                    "rmse_target": m_target["rmse"],
                    "n_test": len(test),
                    "n_train": len(train),
                }
            )
            biases.append(bias.to_frame().assign(target=method, model=model).reset_index())
        print(f"test {method}: fitted in {time.time() - t0:.0f}s")
    res = pd.DataFrame(rows)
    res.to_csv("results/target_comparison.csv", index=False)
    pd.concat(biases, ignore_index=True).to_parquet(
        "results/target_comparison_creators.parquet", index=False
    )
    print(res.round(4).to_string(index=False))

    # --- criterion (docs/plan.md, fixed before running) ---
    b = res.set_index(["target", "model"])["median_abs_bias"]
    ratio = b[("roll", "S0_RF")] / b[("rel", "S0_RF")]
    roll_cv = cv[cv["target"].eq("roll")]
    n_beat = int((roll_cv["rmse"] < roll_cv["rmse_zero"]).sum())
    halves, beats = ratio <= 0.5, n_beat == len(roll_cv)
    print(
        f"\nCriterion: median |bias| roll / rel = {b[('roll', 'S0_RF')]:.4f} / "
        f"{b[('rel', 'S0_RF')]:.4f} = {ratio:.3f} (need <= 0.5): {halves}; "
        f"model beats predict-0 in {n_beat}/{len(roll_cv)} CV folds: {beats}; "
        f"MET: {halves and beats}"
    )


if __name__ == "__main__":
    main()
