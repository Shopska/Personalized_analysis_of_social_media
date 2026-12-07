"""Why does B1 without new features give CV 0.9965 in NB11 but 0.9987 in fe/step0-baseline?

Both configurations, and every mix of them, are scored in one harness
(``fe_eval.cv_per_fold``) on the same 4 chronological folds, same seed, same target
re-centring. The configurations differ in three factors:

- features: ``90`` = fe_eval baseline (no ``emotions``, ``cat_dominant_emotion``,
  ``emotion_max_vs_creator``) vs ``97`` = main set (no ``emotions`` group only);
- preprocessing: ``global`` (fitted once on all train, ``features.parquet``) vs
  ``per_fold`` (refitted on each fold's train part, ``pipeline.cv_fold_data``);
- trees: ``n_estimators`` 100 (fe_eval.rf_params) vs 300 (tuned B1_RF); the other RF
  parameters are the same in both (min_samples_split 5, min_samples_leaf 5,
  max_features 0.3, max_depth None).

The 2×2×2 grid gives each factor's contribution as its Shapley value (average marginal
change over all orders in which the factors can be switched); the contributions add up
exactly to the difference between the two corners. Olia's saved Colab run
(``results/fe_baseline.json``) is compared with the same configuration run here.

    python scripts/compare_baselines.py  ->  results/baseline_discrepancy.csv
"""

import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from creator_analytics import fe_eval  # noqa: E402
from creator_analytics.config import load_config  # noqa: E402
from creator_analytics.pipeline import cv_fold_data, cv_folds_for, load_processed  # noqa: E402

FACTORS = {
    "features": ("90", "97"),
    "preprocessing": ("global", "per_fold"),
    "trees": (100, 300),
}


def emotion_derived(names: list[str], groups: dict, ev: dict) -> set[str]:
    drop = {f for g in ev["exclude_groups"] for f in groups.get(g, [])}
    drop |= {f for f in names if f.startswith(tuple(ev.get("exclude_prefixes", [])))}
    return drop | set(ev.get("exclude_features", []))


def shapley(means: dict) -> dict:
    """Shapley value of each factor for f(all mine) − f(all Olia's)."""
    names = list(FACTORS)
    out = {n: 0.0 for n in names}
    orders = list(itertools.permutations(names))
    for order in orders:
        state = {n: FACTORS[n][0] for n in names}
        for n in order:
            before = means[tuple(state[k] for k in names)]
            state[n] = FACTORS[n][1]
            out[n] += means[tuple(state[k] for k in names)] - before
    return {n: v / math.factorial(len(names)) for n, v in out.items()}


def main() -> None:
    cfg = load_config("config/default.yaml")
    ev, seed = cfg["fe_eval"], cfg["seed"]
    data, spec = load_processed(cfg)
    train = data[data["split"].eq("train")].reset_index(drop=True)

    index_folds = cv_folds_for(cfg, train)
    fold_data = cv_fold_data(cfg, train)
    assert fe_eval.fold_signature(index_folds) == fe_eval.fold_signature(fold_data)
    olia = json.loads(Path(ev["baseline_path"]).read_text(encoding="utf-8"))
    assert fe_eval.fold_signature(index_folds) == olia["folds"], "folds differ from Olia's"

    main_feats = spec["features"]
    feat_lists = {
        ("97", "global"): main_feats,
        ("90", "global"): [
            f for f in main_feats if f not in emotion_derived(main_feats, spec["groups"], ev)
        ],
        ("97", "per_fold"): [f.features for f in fold_data],
        ("90", "per_fold"): [
            [x for x in f.features if x not in emotion_derived(f.features, f.groups, ev)]
            for f in fold_data
        ],
    }
    assert feat_lists[("90", "global")] == olia["features"], "90-feature list differs"

    rows = []
    for feats_key, prep, trees in itertools.product(*FACTORS.values()):
        params = {**ev["rf_params"], "n_estimators": trees}
        feats = feat_lists[(feats_key, prep)]
        folds = index_folds if prep == "global" else fold_data
        t0 = time.time()
        res = fe_eval.cv_per_fold(train, feats, folds, params, seed=seed)
        n_feats = len(feats) if prep == "global" else max(len(f) for f in feats)
        for _, r in res.iterrows():
            rows.append(
                {
                    "features": feats_key,
                    "preprocessing": prep,
                    "trees": trees,
                    "n_features": n_feats,
                    "fold": int(r["fold"]),
                    "rmse": r["rmse"],
                }
            )
        print(
            f"features {feats_key} | {prep:8s} | {trees} trees: CV RMSE "
            f"{res['rmse'].mean():.4f}  folds {res['rmse'].round(4).tolist()}  "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )

    out = pd.DataFrame(rows)
    out.to_csv("results/baseline_discrepancy.csv", index=False)
    means = out.groupby(list(FACTORS))["rmse"].mean().to_dict()
    olia_local = means[tuple(v[0] for v in FACTORS.values())]
    mine = means[tuple(v[1] for v in FACTORS.values())]
    print(
        f"\nOlia's run in Colab: {olia['cv_rmse_mean']:.4f}; same config here: {olia_local:.4f} "
        f"(environment {olia['cv_rmse_mean'] - olia_local:+.4f})"
    )
    print(f"Mine here: {mine:.4f}; difference to Olia's config here: {mine - olia_local:+.4f}")
    for k, v in shapley(means).items():
        print(f"  {k:14s} {v:+.4f}")


if __name__ == "__main__":
    main()
