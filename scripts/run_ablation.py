"""Feature ablation CV for B1 (global RF) — saves results/ablation_<split>.csv.

Trains B1 across all feature combinations with the CV scheme from the config
(chronological expanding-window CV within each creator, 14-day embargo; the relative
target is re-centred on each fold's train rows). The fitted feature steps (imputation,
*_vs_creator, top hashtags, rare categories, redundancy filter) are refitted on each
fold's train part, and combinations are formed per fold from the fold's own groups.

The ablation runs on the full candidate set, including the ``emotions`` group that the
final feature set leaves out (``features.exclude_groups``): it is the evidence for that
choice. Only CV is used; the test split is not touched. Per-fold RMSEs are saved
(``cv_rmse_f1`` …) so that differences to ``all_features`` can be judged fold by fold.

Run from the project root:
    python scripts/run_ablation.py

The old random-split results stay in results/ablation.csv (notebook 07).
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
from creator_analytics.ablation import (  # noqa: E402
    build_combinations,
    build_group_map,
    cv_global_rf,
)
from creator_analytics.config import load_config  # noqa: E402
from creator_analytics.pipeline import cv_fold_data, split_label  # noqa: E402

# ── Load data ─────────────────────────────────────────────────────────────────
cfg = load_config("config/default.yaml")
PROCESSED = Path(cfg["paths"]["processed_dir"])
SEED = cfg["seed"]

print("Loading data...")
data, spec = fe.load_feature_table(PROCESSED)

SPLIT = split_label(cfg)
train = data[data["split"].eq("train")].reset_index(drop=True)
y_train = train["target_rel"]
auth_train = train["author_id"]
TARGET_ABS = train["target_abs"] if cfg["cv"].get("method") == "chrono" else None

# candidate set = final config with the excluded groups put back (emotion_max is kept over
# its near-duplicate emotion_entropy, as in the feature set that was ablated before)
cand_cfg = copy.deepcopy(cfg)
cand_cfg["features"]["keep_priority"] = ["emotion_max"]
CV = cv_fold_data(cand_cfg, train, exclude_groups=[])

print(f"Split: {SPLIT}  Train: {len(train):,}  Creators: {auth_train.nunique()}  Folds: {len(CV)}")

# ── Configs (fixed, no re-search) ─────────────────────────────────────────────
B1_PARAMS = {
    "n_estimators": 100,
    "min_samples_split": 5,
    "min_samples_leaf": 5,
    "max_features": 0.3,
    "max_depth": None,
}

# ── Combinations (per fold: generated columns can differ between folds) ───────
EMOTION_DERIVED = {"emotion_max_vs_creator"}  # + cat_dominant_emotion (prefix below)


def fold_combos(fold) -> list[dict]:
    groups = build_group_map({"groups": fold.groups})
    combos = build_combinations(fold.features, groups)
    emo = set(fold.groups.get("emotions", [])) | EMOTION_DERIVED
    combos.append(
        {
            "combination": "without_emotions_all",
            "type": "meaningful",
            "groups_label": "all−emotions−emotion_max_vs_creator−dominant_emotion_*",
            "features": [
                f for f in fold.features if f not in emo and not f.startswith("dominant_emotion_")
            ],
        }
    )
    return combos


per_fold = [fold_combos(f) for f in CV]
combos = per_fold[-1]
assert all([c["combination"] for c in pf] == [c["combination"] for c in combos] for pf in per_fold)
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
    feats = [pf[i - 1]["features"] for pf in per_fold]
    if not all(feats):
        print(f"  [{i:2d}/{len(combos)}] {combo['combination']:30s}  SKIP (0 features)")
        continue
    t0 = time.time()
    fold_metrics = cv_global_rf(
        None,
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
    b1_records.append(
        {
            "model": "B1_RF_global",
            "split": SPLIT,
            "combination": combo["combination"],
            "type": combo["type"],
            "groups_label": combo["groups_label"],
            "n_features": len(feats[-1]),
            **agg,
            **{f"cv_rmse_f{k + 1}": m["rmse"] for k, m in enumerate(fold_metrics)},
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
    fold_cols = [c for c in df.columns if c.startswith("cv_rmse_f")]
    deltas = df[fold_cols].to_numpy() - baseline[fold_cols].to_numpy()
    df["delta_fold_std"] = deltas.std(axis=1, ddof=1)
    df["delta_folds_positive"] = (deltas > 0).sum(axis=1)

# ── Save ──────────────────────────────────────────────────────────────────────
out = Path(f"results/ablation_{SPLIT}.csv")
df.to_csv(out, index=False)
print(f"\nSaved {out}  ({len(df)} rows)")
print(df[["combination", "n_features", "cv_rmse_mean", "rmse_vs_baseline"]].to_string())
