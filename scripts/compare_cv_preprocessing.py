"""Does fitting the feature preprocessing once on all train leak into chronological CV?

Compares the CV RMSE of B1 / B2 / C1 with their hyperparameters fixed (the values tuned
in commit cc7ce7d, 105 features incl. ``emotions``) under three ways of building the
fold features:

- ``global``: imputation, ``*_vs_creator``, top hashtags, rare categories and the
  redundancy filter fitted once on the whole train split (the old pipeline);
- ``per_fold``: the same steps refitted on each fold's train part (new pipeline),
  same 105-feature candidate set;
- ``per_fold_no_emotions``: per-fold preprocessing, final set without ``emotions``.

The fold loop is the one used by the hyperparameter search (``models.search_*``): RF
trains on a 50k-row subsample of each fold, XGBoost / LightGBM use early stopping on the
validation fold. Saves ``results/cv_preprocessing_check.csv`` (one row per model,
variant and fold). Needs ``data/processed`` from ``python -m creator_analytics build``.

    python scripts/compare_cv_preprocessing.py
"""

import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from creator_analytics import features as fe  # noqa: E402
from creator_analytics.config import load_config  # noqa: E402
from creator_analytics.models import (  # noqa: E402
    FoldData,
    _cv_folds,
    _rf_pipeline,
)
from creator_analytics.pipeline import cv_fold_data, cv_folds_for, feature_params  # noqa: E402

PARAMS = {  # tuned with chronological CV, global preprocessing, 105 features (cc7ce7d)
    "B1_RF": {
        "n_estimators": 300,
        "min_samples_split": 5,
        "min_samples_leaf": 5,
        "max_features": 0.3,
        "max_depth": None,
    },
    "B2_XGB": {
        "max_depth": 6,
        "learning_rate": 0.07,
        "subsample": 0.77,
        "colsample_bytree": 0.6,
        "reg_alpha": 1.0,
        "reg_lambda": 0.78,
        "min_child_weight": 5,
    },
    "C1_global_LGBM": {
        "num_leaves": 255,
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.62,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 1.18,
        "min_child_samples": 10,
    },
}
OLD_FEATURES = {"keep_priority": ["emotion_max"], "exclude_groups": []}


def fold_rmses(name: str, folds: list, seed: int, subsample_n: int = 50_000) -> list[float]:
    import lightgbm as lgb
    from xgboost import XGBRegressor

    rng = np.random.RandomState(seed)
    out = []
    for X_tr, y_tr, X_va, y_va in folds:
        if name == "B1_RF":
            if len(y_tr) > subsample_n:
                rows = rng.choice(len(y_tr), size=subsample_n, replace=False)
                X_tr, y_tr = X_tr[rows], y_tr[rows]
            pred = _rf_pipeline(PARAMS[name], seed).fit(X_tr, y_tr).predict(X_va)
        elif name == "B2_XGB":
            mdl = XGBRegressor(
                **PARAMS[name],
                n_estimators=1500,
                tree_method="hist",
                early_stopping_rounds=50,
                eval_metric="rmse",
                random_state=seed,
            )
            pred = mdl.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False).predict(X_va)
        else:
            mdl = lgb.LGBMRegressor(
                **PARAMS[name], n_estimators=1500, random_state=seed, verbose=-1
            )
            mdl.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
            )
            pred = mdl.predict(X_va)
        out.append(float(np.sqrt(np.mean((y_va - pred) ** 2))))
    return out


def main() -> None:
    cfg = load_config("config/default.yaml")
    seed = cfg["seed"]
    old_cfg = copy.deepcopy(cfg)
    old_cfg["features"].update(OLD_FEATURES)

    base, base_groups = fe.load_base_table(cfg["paths"]["processed_dir"])
    table, sel, _ = fe.fit_transform_features(
        base, base_groups, **feature_params(old_cfg, exclude_groups=[])
    )
    train = table[table["split"].eq("train")].reset_index(drop=True)
    print(f"train {len(train):,} rows, global candidate set {len(sel.features)} features")
    X_glob, auth, ta = train[sel.features], train["author_id"], train["target_abs"]

    variants = {
        "global": cv_folds_for(cfg, train),
        "per_fold": cv_fold_data(old_cfg, train, exclude_groups=[]),
        "per_fold_no_emotions": cv_fold_data(cfg, train),
    }
    rows = []
    for variant, cv in variants.items():
        n_feats = len(sel.features) if not isinstance(cv[0], FoldData) else len(cv[-1].features)
        arrays = _cv_folds(X_glob, train["target_rel"], auth, len(cv), seed, cv, ta)
        for name in PARAMS:
            t0 = time.time()
            for k, r in enumerate(fold_rmses(name, arrays, seed)):
                rows.append(
                    {
                        "model": name,
                        "variant": variant,
                        "fold": k + 1,
                        "rmse": r,
                        "n_features_last_fold": n_feats,
                    }
                )
            mean = np.mean(
                [r["rmse"] for r in rows if r["model"] == name and r["variant"] == variant]
            )
            print(f"{variant:22s} {name:15s} CV RMSE {mean:.4f}  ({time.time() - t0:.0f}s)")

    out = pd.DataFrame(rows)
    out.to_csv("results/cv_preprocessing_check.csv", index=False)
    summary = out.pivot_table(index="model", columns="variant", values="rmse", aggfunc="mean")
    summary["per_fold − global"] = summary["per_fold"] - summary["global"]
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
