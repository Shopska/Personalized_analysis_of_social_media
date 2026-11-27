"""Feature ablation CV for B1 (global RF) — saves results/ablation_<split>.csv.

Trains B1 across all feature combinations with the CV scheme from the config
(chronological expanding-window CV within each creator, 14-day embargo; the relative
target is re-centred on each fold's train rows). Model selection uses CV only; test
metrics are added afterwards for a few reference combinations (all features,
leave-one-out of emotions and creator_context) and are not used for any choice.

Run from the project root:
    python scripts/run_ablation.py

The old random-split results stay in results/ablation.csv (notebook 07).
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from creator_analytics import features as fe  # noqa: E402
from creator_analytics.ablation import (  # noqa: E402
    build_combinations,
    build_group_map,
    cv_global_rf,
)
from creator_analytics.config import load_config  # noqa: E402
from creator_analytics.evaluate import compute_metrics  # noqa: E402
from creator_analytics.pipeline import cv_folds_for, split_label  # noqa: E402

# ── Load data ─────────────────────────────────────────────────────────────────
cfg = load_config("config/default.yaml")
PROCESSED = Path(cfg["paths"]["processed_dir"])
SEED = cfg["seed"]

print("Loading data...")
data, spec = fe.load_feature_table(PROCESSED)

FEATURES_GLOBAL = spec["features"]

SPLIT = split_label(cfg)
train = data[data["split"].eq("train")].reset_index(drop=True)
test = data[data["split"].eq("test")].reset_index(drop=True)
X_train_global = train[FEATURES_GLOBAL]
y_train = train["target_rel"]
auth_train = train["author_id"]
CV = cv_folds_for(cfg, train)
TARGET_ABS = train["target_abs"] if cfg["cv"].get("method") == "chrono" else None
TEST_EVAL = {"all_features", "LOO_emotions", "LOO_creator_context"}

print(f"Split: {SPLIT}  Train: {len(train):,}  Creators: {auth_train.nunique()}  Folds: {len(CV)}")

# ── Configs (fixed, no re-search) ─────────────────────────────────────────────
B1_PARAMS = {
    "n_estimators": 100,
    "min_samples_split": 5,
    "min_samples_leaf": 5,
    "max_features": 0.3,
    "max_depth": None,
}

# ── Combinations ──────────────────────────────────────────────────────────────
GROUPS = build_group_map(spec)
combos = build_combinations(FEATURES_GLOBAL, GROUPS)
print(f"Combinations: B1={len(combos)}")

# ── Helpers ───────────────────────────────────────────────────────────────────


def aggregate_folds(fold_metrics: list[dict]) -> dict:
    keys = fold_metrics[0].keys()
    return {f"cv_{k}_mean": float(np.mean([f[k] for f in fold_metrics])) for k in keys} | {
        f"cv_{k}_std": float(np.std([f[k] for f in fold_metrics], ddof=1)) for k in keys
    }


# ── B1 ablation ───────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"B1 global RF — {len(combos)} combinations, {len(CV)}-fold {cfg['cv'].get('method')} CV")
print("=" * 60)

b1_records = []
t_b1_start = time.time()
for i, combo in enumerate(combos, 1):
    feats = combo["features"]
    if not feats:
        print(f"  [{i:2d}/{len(combos)}] {combo['combination']:30s}  SKIP (0 features)")
        continue
    t0 = time.time()
    fold_metrics = cv_global_rf(
        X_train_global,
        y_train,
        auth_train,
        features=feats,
        rf_params=B1_PARAMS,
        seed=SEED,
        cv=CV,
        target_abs=TARGET_ABS,
    )
    agg = aggregate_folds(fold_metrics)
    elapsed = time.time() - t0
    print(
        f"  [{i:2d}/{len(combos)}] {combo['combination']:30s}  "
        f"RMSE={agg['cv_rmse_mean']:.4f}±{agg['cv_rmse_std']:.4f}  "
        f"Spear={agg['cv_spearman_mean']:.4f}  {elapsed:.0f}s"
    )
    test_cols = {}
    if combo["combination"] in TEST_EVAL:
        rf = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("rf", RandomForestRegressor(**B1_PARAMS, n_jobs=-1, random_state=SEED)),
            ]
        ).fit(X_train_global[feats], y_train)
        tm = compute_metrics(test["target_rel"], rf.predict(test[feats]))
        test_cols = {f"test_{k}": tm[k] for k in ["rmse", "mae", "spearman"]}
    b1_records.append(
        {
            "model": "B1_RF_global",
            "split": SPLIT,
            "combination": combo["combination"],
            "type": combo["type"],
            "groups_label": combo["groups_label"],
            "n_features": len(feats),
            **agg,
            **test_cols,
        }
    )

print(f"B1 total: {(time.time()-t_b1_start)/60:.1f} min")

# ── Compute delta vs baseline (all_features) ──────────────────────────────────
df = pd.DataFrame(b1_records)

baseline = df[df["combination"] == "all_features"]
if not baseline.empty:
    base_rmse = baseline["cv_rmse_mean"].iloc[0]
    base_spear = baseline["cv_spearman_mean"].iloc[0]
    df["rmse_vs_baseline"] = df["cv_rmse_mean"] - base_rmse
    df["spearman_vs_baseline"] = df["cv_spearman_mean"] - base_spear

# ── Save ──────────────────────────────────────────────────────────────────────
out = Path(f"results/ablation_{SPLIT}.csv")
df.to_csv(out, index=False)
print(f"\nSaved {out}  ({len(df)} rows)")
print(df[["combination", "n_features", "cv_rmse_mean", "rmse_vs_baseline"]].to_string())
