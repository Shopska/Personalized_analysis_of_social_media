"""Plan step 8: do the groups that failed in the global RF help individual creators?

    python scripts/run_per_creator.py
    python scripts/run_per_creator.py --groups hooks emotions --n-shuffles 5

Stage 1 (global RF + OOB residuals, a few minutes per fold) is cached per fold in
--cache-dir; a second run only re-does stage 2 (seconds). Delete the cache after any
change to the data, the features or the RF params.

Needs data/processed built with every candidate group (hooks needs the label cache):

    python -m creator_analytics --override new_groups.hooks.enabled=true build

Writes results/per_creator_step8.json, results/per_creator_folds.csv,
results/per_creator_coefs.csv (slopes per creator, last fold) and appends one row per
group to results/fe_experiments.csv (step 8).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from creator_analytics import fe_eval
from creator_analytics import features as fe
from creator_analytics import per_creator as pcr
from creator_analytics.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--config", default="config/default.yaml")
    p.add_argument("--groups", nargs="+", help="default: config per_creator.groups")
    p.add_argument("--cache-dir", help="default: config per_creator.cache_dir")
    p.add_argument("--n-shuffles", type=int, help="default: config per_creator")
    p.add_argument("--k-offset", type=float, help="default: config per_creator")
    p.add_argument("--out", default="results/per_creator_step8.json")
    p.add_argument(
        "--no-log", action="store_true", help="do not append to fe_experiments.csv"
    )
    args = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    cfg = load_config(args.config)
    pc = cfg.get("per_creator") or {}
    args.groups = args.groups or list(pc.get("groups", pcr.CANDIDATE_GROUPS))
    args.cache_dir = args.cache_dir or pc.get("cache_dir", "data/interim/per_creator")
    if args.n_shuffles is None:
        args.n_shuffles = int(pc.get("n_shuffles", 3))
    if args.k_offset is None:
        args.k_offset = float(pc.get("k_offset", 5))
    alphas = [float(a) for a in pc.get("alphas", pcr.ALPHAS)]
    data, _ = fe.load_feature_table(cfg["paths"]["processed_dir"])
    train = data[data["split"].eq("train")].reset_index(drop=True)
    base, base_groups = fe.load_base_table(cfg["paths"]["processed_dir"])
    missing = [g for g in args.groups if g != "emotions" and g not in base_groups]
    if missing:
        sys.exit(
            f"Groups {missing} are not in data/processed. Rebuild with them, e.g. "
            "`python -m creator_analytics --override new_groups.hooks.enabled=true build`"
        )
    del base

    t0 = time.time()
    res = pcr.run(
        cfg,
        train,
        args.groups,
        cache_dir=args.cache_dir,
        alphas=alphas,
        k_offset=args.k_offset,
        n_shuffles=args.n_shuffles,
    )
    folds_table = res.pop("folds_table")
    res["variance"] = pcr.variance_share_creator(train)
    mt = pcr.metrics_table(folds_table, res["verdicts"])
    res["metrics_mean_over_folds"] = mt.reset_index().to_dict(orient="records")
    Path("results").mkdir(exist_ok=True)
    folds_table.to_csv("results/per_creator_folds.csv", index=False)
    res["k_offset"], res["n_shuffles"], res["alphas"] = (
        args.k_offset,
        args.n_shuffles,
        alphas,
    )
    res["global_excluded_groups"] = pcr.build_exclude_groups(cfg, args.groups)
    res["seconds"] = round(time.time() - t0)
    Path(args.out).write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"\nM0 (creator offset) − global RF, RMSE per fold: {res['M0_vs_global_per_fold']}"
    )
    print(
        f"{'variant':12s} {'alpha':>6s} {'cols':>4s}  {'Δ vs M0 per fold':40s} "
        f"{'Δ vs shuffled':40s} excess share   verdict (all / w/o fold 1)"
    )
    for v in res["verdicts"]:
        print(
            f"{v['variant']:12s} {v['alpha']:6.0f} {v['n_cols']:4d}  {v['d_vs_M0']!s:40s} "
            f"{v['d_vs_null']!s:40s} {v['excess_share']!s:14s} "
            f"{v['verdict_all_folds']} / {v['verdict_folds_without_1']}"
        )

    v_ = res["variance"]
    print(
        f"\nVariance of log-views: {v_['share_between_creators']:.1%} between creators, "
        f"{v_['share_within_creators']:.1%} within (what the per-video models try to explain)"
    )
    print(
        "\nMetrics on the relative target, mean over folds (group rows at their alpha):"
    )
    print(mt.to_string())

    # which advice can be trusted: permutation test per creator x feature, last fold
    k_last = cfg["cv"]["n_splits"]
    cache_ = Path(args.cache_dir)
    rel_rows, rel_sum = [], []
    for v in res["verdicts"]:
        if v["variant"] == "+all":
            continue
        t0_ = time.time()
        rel, summ = pcr.reliability(
            cache_ / f"fold{k_last}.parquet",
            cache_ / f"fold{k_last}.json",
            v["variant"][1:],
            v["alpha"],
            args.k_offset,
        )
        rel.insert(0, "variant", v["variant"])
        rel_rows.append(rel)
        rel_sum.append(summ)
        print(
            f"  reliability {v['variant']:10s} pairs {summ['share_pairs_reliable']:.1%} "
            f"(null {summ['share_pairs_reliable_null']:.1%}), creators with advice "
            f"{summ['share_creators_with_advice']:.1%} (null "
            f"{summ['share_creators_with_advice_null']:.1%}); val: better than offset "
            f"{summ['val_share_better_with_advice']} with advice vs "
            f"{summ['val_share_better_without_advice']} without  ({time.time() - t0_:.0f}s)"
        )
    res["reliability_last_fold"] = rel_sum
    pd.concat(rel_rows, ignore_index=True).round(5).to_csv(
        "results/per_creator_reliability.csv", index=False
    )
    Path(args.out).write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # slopes per creator on the last fold (most data), for the advice part
    k = cfg["cv"]["n_splits"]
    cache = Path(args.cache_dir)
    coefs = []
    for v in res["verdicts"]:
        c = pcr.coefficients(
            cache / f"fold{k}.parquet",
            cache / f"fold{k}.json",
            v["variant"][1:],
            v["alpha"],
            args.k_offset,
        )
        c.insert(0, "variant", v["variant"])
        coefs.append(c)
    pd.concat(coefs, ignore_index=True).round(5).to_csv(
        "results/per_creator_coefs.csv", index=False
    )

    if not args.no_log:
        m0 = folds_table[folds_table["variant"].eq("M0")].sort_values("fold")["rmse"]
        fe_eval.append_log(
            cfg["fe_eval"]["log_path"],
            {
                "step": 8,
                "name": "M0_creator_offset",
                "vs": "global RF (OOB residuals)",
                "cv_rmse_mean": float(m0.mean()),
                "rmse_per_fold": m0.tolist(),
                "delta_per_fold": res["M0_vs_global_per_fold"],
                "delta_mean": float(np.mean(res["M0_vs_global_per_fold"])),
                "n_folds_better": int(sum(d < 0 for d in res["M0_vs_global_per_fold"])),
                "comment": "per-creator offset on top of the global RF (+follower_growth)",
            },
        )
        for v in res["verdicts"]:
            real = folds_table[
                folds_table["variant"].eq(v["variant"])
                & folds_table["alpha"].eq(v["alpha"])
            ].sort_values("fold")["rmse"]
            fe_eval.append_log(
                cfg["fe_eval"]["log_path"],
                {
                    "step": 8,
                    "name": f"per_creator{v['variant']}",
                    "vs": "M0_creator_offset",
                    "n_features": v["n_cols"],
                    "cv_rmse_mean": v["rmse_mean"],
                    "rmse_per_fold": real.tolist(),
                    "delta_per_fold": v["d_vs_M0"],
                    "delta_mean": float(np.mean(v["d_vs_M0"])),
                    "n_folds_better": int(sum(d < 0 for d in v["d_vs_M0"])),
                    "verdict": v["verdict_all_folds"],
                    "comment": (
                        f"per-creator ridge alpha={v['alpha']:g}; Δ vs shuffled {v['d_vs_null']}; "
                        f"excess share {v['excess_share']}"
                    ),
                },
            )
    print(
        f"\nDone in {res['seconds']}s -> {args.out}, results/per_creator_folds.csv, "
        "results/per_creator_coefs.csv"
    )


if __name__ == "__main__":
    main()
