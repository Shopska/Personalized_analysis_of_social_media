"""Feature-engineering experiments on the chronological CV (see creator_analytics.fe_eval).

Step 0 — new reference point (global RF without emotion features):

    python scripts/run_fe_eval.py baseline

    Scores the baseline on the 4 chrono CV folds, saves results/fe_baseline.json and
    logs it to results/fe_experiments.csv. Also scores the full feature set (with
    emotions) as a reference and prints the fold-by-fold Δ, so you can see that
    dropping emotions is not worse in any fold (skip with --no-reference).

Later steps — compare a candidate with the saved baseline:

    python scripts/run_fe_eval.py candidate --step 1 --add-group creator_form
    python scripts/run_fe_eval.py candidate --step 4 --drop-group music
    python scripts/run_fe_eval.py --baseline-path results/fe_baseline_local.json \
        candidate --step 5 --add-group form

    --baseline-path overrides fe_eval.baseline_path (e.g. a baseline recomputed in
    another environment; the candidate must run in the same one).

    Groups: those of feature_spec.json plus the groups of its extra feature sets
    (form, drift; fe_eval.harness_groups).

    A candidate = baseline features + groups from feature_spec.json (--add-group) or
    minus groups (--drop-group). Verdict "better" = ΔRMSE < 0 in every fold.

Step 6 — new groups (follower_growth, trends, hooks; notebook 13):

    python scripts/run_fe_eval.py step6

    Re-scores the step-0 baseline with per-fold preprocessing, then baseline + each
    group of fe_eval.step6_groups (built into data/processed), all in one run; logs
    every run and writes fe_eval.step6_summary_path. --groups limits the groups.

Step 7 — ablation (notebook 15):

    python scripts/run_fe_eval.py step7

    Baseline = step-0 features + fe_eval.step7_add_groups (follower_growth), per-fold
    preprocessing, folds built once. Then the baseline minus each group, one at a time.
    A group is dropped if without it the mean ΔRMSE ≤ 0 and RMSE is worse in at most
    fe_eval.step7_max_worse_folds fold(s) (docs/plan.md). If several groups are dropped,
    the baseline minus all of them is scored too. Writes fe_eval.step7_summary_path;
    --groups limits the groups tried. Smoke test (minutes, not for decisions):

    python scripts/run_fe_eval.py --override fe_eval.step7_smoke_creators=150 \
        --override fe_eval.rf_params.n_estimators=10 \
        --override fe_eval.log_path=results/smoke/fe_experiments.csv \
        --override fe_eval.step7_summary_path=results/smoke/fe_step7.json step7

Needs data/processed built on this branch (python -m creator_analytics build).
Run from the project root.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from creator_analytics import fe_eval  # noqa: E402
from creator_analytics import features as fe  # noqa: E402
from creator_analytics.config import load_config  # noqa: E402
from creator_analytics.pipeline import cv_folds_for  # noqa: E402


def load(cfg: dict):
    data, spec = fe.load_feature_table(cfg["paths"]["processed_dir"])
    if spec.get("split", {}).get("method") != cfg["split"]["method"]:
        sys.exit(
            f"data/processed was built with split={spec.get('split')}, config says "
            f"{cfg['split']['method']}. Re-run `python -m creator_analytics build`."
        )
    train = data[data["split"].eq("train")].reset_index(drop=True)
    folds = cv_folds_for(cfg, train)
    return train, spec, folds


def run_cv(train, feats, folds, ev, seed, label):
    t0 = time.time()
    res = fe_eval.cv_per_fold(train, feats, folds, ev["rf_params"], seed=seed)
    print(
        f"  {label:28s} {len(feats):3d} feats  CV RMSE {res['rmse'].mean():.4f}  "
        f"folds {res['rmse'].round(4).tolist()}  ({time.time() - t0:.0f}s)"
    )
    return res


def print_cmp(cmp: dict, label: str):
    print(
        f"  Δ {label}: per fold {[round(x, 4) for x in cmp['delta_per_fold']]}  "
        f"mean {cmp['delta_mean']:+.4f}  better in {cmp['n_folds_better']}/{cmp['n_folds']}"
        f"  → {cmp['verdict']}"
    )


def cmd_baseline(cfg: dict, args) -> None:
    ev, seed = cfg["fe_eval"], cfg["seed"]
    train, spec, folds = load(cfg)
    feats, dropped = fe_eval.resolve_features(
        spec,
        exclude_groups=[g for g in ev["exclude_groups"] if g in spec["groups"]],
        exclude_features=ev.get("exclude_features", []),
        exclude_prefixes=ev.get("exclude_prefixes", []),
    )
    left = set(fe_eval.emotion_features(spec)) & set(feats)
    if left:
        sys.exit(f"Emotion features left in the baseline: {sorted(left)}")

    print(f"Train rows {len(train):,} | creators {train['author_id'].nunique()} | folds:")
    for i, (n_tr, n_va) in enumerate(fe_eval.fold_signature(folds), 1):
        print(f"  fold {i}: train {n_tr:,}  val {n_va:,}")
    print(f"Spec features {len(spec['features'])}; dropped ({len(dropped)}): {dropped}")

    base = run_cv(train, feats, folds, ev, seed, ev["baseline_name"])
    extra = {}
    if not args.no_reference:
        ref = run_cv(train, spec["features"], folds, ev, seed, "reference: all features")
        cmp = fe_eval.compare_folds(ref["rmse"], base["rmse"])
        print_cmp(cmp, "no-emotions − all")
        extra["reference_all_features"] = {
            "n_features": len(spec["features"]),
            "cv_rmse_per_fold": ref["rmse"].round(6).tolist(),
            "cv_rmse_mean": float(ref["rmse"].mean()),
            "delta_no_emotions_vs_all": cmp,
        }
        fe_eval.append_log(
            ev["log_path"],
            {
                "step": 0,
                "name": "S0_ref_all_features",
                "vs": "",
                "n_features": len(spec["features"]),
                "cv_rmse_mean": float(ref["rmse"].mean()),
                "cv_spearman_mean": float(ref["spearman"].mean()),
                "cv_median_creator_spearman_mean": float(ref["median_creator_spearman"].mean()),
                "rmse_per_fold": ref["rmse"].tolist(),
                "comment": "reference: chrono-split feature set incl. emotions",
            },
        )

    payload = fe_eval.save_baseline(
        ev["baseline_path"],
        ev["baseline_name"],
        feats,
        dropped,
        base,
        ev["rf_params"],
        folds,
        extra,
    )
    fe_eval.append_log(
        ev["log_path"],
        {
            "step": 0,
            "name": ev["baseline_name"],
            "vs": "S0_ref_all_features" if extra else "",
            "n_features": len(feats),
            "cv_rmse_mean": payload["cv_rmse_mean"],
            "cv_spearman_mean": payload["cv_spearman_mean"],
            "cv_median_creator_spearman_mean": payload["cv_median_creator_spearman_mean"],
            "rmse_per_fold": base["rmse"].tolist(),
            **(
                {
                    k: extra["reference_all_features"]["delta_no_emotions_vs_all"][k]
                    for k in ("delta_per_fold", "delta_mean", "n_folds_better", "verdict")
                }
                if extra
                else {}
            ),
            "comment": "step 0 baseline: global RF without emotion features",
        },
    )
    print(f"\nSaved {ev['baseline_path']} and appended to {ev['log_path']}")


def cmd_candidate(cfg: dict, args) -> None:
    ev, seed = cfg["fe_eval"], cfg["seed"]
    train, spec, folds = load(cfg)
    baseline = fe_eval.load_baseline(ev["baseline_path"])
    fe_eval.check_same_folds(baseline, folds)

    groups = fe_eval.harness_groups(spec)
    feats = list(baseline["features"])
    for g in args.add_group:
        if g not in groups:
            sys.exit(f"Group {g!r} not in feature_spec.json; known: {sorted(groups)}")
        feats += [f for f in groups[g] if f not in feats]
    for g in args.drop_group:
        drop = set(groups.get(g, []))
        if not drop:
            sys.exit(f"Group {g!r} not in feature_spec.json")
        feats = [f for f in feats if f not in drop]
    name = args.name or "+".join(
        [f"+{g}" for g in args.add_group] + [f"-{g}" for g in args.drop_group]
    )

    print(f"Baseline {baseline['name']}: CV RMSE {baseline['cv_rmse_mean']:.4f}")
    res = run_cv(train, feats, folds, ev, seed, name)
    cmp = fe_eval.compare_folds(baseline["cv_rmse_per_fold"], res["rmse"])
    print_cmp(cmp, f"{name} − baseline")
    fe_eval.append_log(
        ev["log_path"],
        {
            "step": args.step,
            "name": name,
            "vs": baseline["name"],
            "n_features": len(feats),
            "cv_rmse_mean": float(res["rmse"].mean()),
            "cv_spearman_mean": float(res["spearman"].mean()),
            "cv_median_creator_spearman_mean": float(res["median_creator_spearman"].mean()),
            "rmse_per_fold": res["rmse"].tolist(),
            **{k: cmp[k] for k in ("delta_per_fold", "delta_mean", "n_folds_better", "verdict")},
            "comment": args.comment,
        },
    )


def cmd_step6(cfg: dict, args) -> None:
    import json

    ev = cfg["fe_eval"]
    train, spec, _ = load(cfg)
    _, base_groups = fe.load_base_table(cfg["paths"]["processed_dir"])
    groups = args.groups or ev["step6_groups"]
    missing = [g for g in groups if g not in base_groups]
    if missing:
        print(f"Not in data/processed (switched off in new_groups?), skipped: {missing}")
    groups = [g for g in groups if g in base_groups]
    t0 = time.time()
    summary = fe_eval.run_group_candidates(cfg, train, groups, step=6)
    b = summary["baseline"]
    print(
        f"\n{b['name']}: CV RMSE {b['cv_rmse_mean']:.4f} folds {b['cv_rmse_per_fold']} "
        f"(saved step 0, global preprocessing: {b['saved_step0_cv_rmse_mean']}; "
        f"same folds: {b['same_folds_as_saved_step0']})"
    )
    for name, c in summary["candidates"].items():
        if c["verdict"] == "no_columns":
            print(f"  {name}: no columns left (not built, or all filtered out)")
            continue
        print_cmp(c, f"{name} − baseline")
    print(f"Kept groups: {summary['kept_groups']}  ({time.time() - t0:.0f}s)")
    path = Path(ev.get("step6_summary_path", "results/fe_step6.json"))
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {path} and appended to {ev['log_path']}")


def cmd_step7(cfg: dict, args) -> None:
    import json

    from creator_analytics.utils import setup_logging

    setup_logging()
    ev = cfg["fe_eval"]
    train, _, _ = load(cfg)
    n_smoke = ev.get("step7_smoke_creators")
    if n_smoke:  # smoke test: a random subset of creators, not for decisions
        rng = np.random.default_rng(cfg["seed"])
        creators = train["author_id"].unique()
        keep = rng.choice(creators, size=min(int(n_smoke), len(creators)), replace=False)
        train = train[train["author_id"].isin(keep)].reset_index(drop=True)
        print(f"SMOKE TEST: {len(keep)} creators, {len(train):,} train rows")
    t0 = time.time()
    summary = fe_eval.run_group_ablation(
        cfg,
        train,
        add_groups=ev.get("step7_add_groups", []),
        groups=args.groups,
        step=7,
        max_worse_folds=ev.get("step7_max_worse_folds", 1),
    )
    b = summary["baseline"]
    print(
        f"\n{b['name']} (step 0 + {b['added_groups']}): CV RMSE {b['cv_rmse_mean']:.4f} "
        f"folds {b['cv_rmse_per_fold']}"
    )
    print(f"Rule: {summary['rule']}  (Δ = without the group − baseline)")
    for name, c in summary["candidates"].items():
        print_cmp(c, f"{name} − baseline")
        print(f"      → {c['ablation']}")
    print(f"Dropped: {summary['dropped_groups']}")
    print(f"Kept:    {summary['kept_groups']}  ({time.time() - t0:.0f}s)")
    path = Path(ev.get("step7_summary_path", "results/fe_step7.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {path} and appended to {ev['log_path']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default="config/default.yaml")
    p.add_argument(
        "--baseline-path",
        default=None,
        help="baseline JSON to write (baseline) or compare with (candidate); "
        "default fe_eval.baseline_path",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline", help="step 0: score and save the no-emotions RF baseline")
    b.add_argument("--no-reference", action="store_true", help="skip the all-features run")
    c = sub.add_parser("candidate", help="compare a feature set with the saved baseline")
    c.add_argument("--step", type=int, required=True)
    c.add_argument("--add-group", action="append", default=[])
    c.add_argument("--drop-group", action="append", default=[])
    c.add_argument("--name", default="")
    c.add_argument("--comment", default="")
    s6 = sub.add_parser("step6", help="step 6: baseline + each new group, per-fold preprocessing")
    s6.add_argument("--groups", nargs="*", default=None)
    s7 = sub.add_parser("step7", help="step 7: leave-one-group-out ablation, per-fold")
    s7.add_argument("--groups", nargs="*", default=None)
    p.add_argument("--override", action="append", default=[])
    args = p.parse_args()

    cfg = load_config(args.config, args.override)
    if args.baseline_path:
        cfg["fe_eval"]["baseline_path"] = args.baseline_path
    {"baseline": cmd_baseline, "candidate": cmd_candidate, "step6": cmd_step6, "step7": cmd_step7}[
        args.cmd
    ](cfg, args)


if __name__ == "__main__":
    main()
