"""Final global RF on all train rows → the one evaluation on test → SHAP (notebook 17).

    python scripts/run_final_model.py
    python scripts/run_final_model.py --shap-rows 400 --shap-jobs 2
    python scripts/run_final_model.py --skip-shap          # metrics and reliability only

Needs data/processed built with the per-creator candidate groups, as for
scripts/run_per_creator.py (NB16). The fitted model and its train/test frame are cached
in --cache-dir (fit ~3–5 min); SHAP chunks too, so an interrupted run resumes.

Writes:
    results/final_test.json                    test metrics, alphas, reliability summary, SHAP info
    results/final_test_metrics.csv             one row per model on test
    results/final_test_predictions.parquet     video_id, author_id, y, global / +offset predictions
    results/per_creator_reliability_final.csv  personal slopes on all train, checked on test
    results/shap_final_test.parquet            SHAP of the global RF
                                               (ids, y, pred, one column per feature)
    results/shap_final_X.parquet               feature values of the same rows
    results/shap_final_importance.csv          mean |SHAP| and direction per feature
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

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from creator_analytics import features as fe  # noqa: E402
from creator_analytics import final_model as fm  # noqa: E402
from creator_analytics import per_creator as pcr  # noqa: E402
from creator_analytics.config import load_config  # noqa: E402

logger = logging.getLogger("final")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="config/default.yaml")
    p.add_argument("--groups", nargs="+", help="default: config per_creator.groups")
    p.add_argument("--cache-dir", default="data/interim/final")
    p.add_argument("--step8", default="results/per_creator_step8.json")
    p.add_argument("--shap-rows", type=int, default=800)
    p.add_argument("--shap-jobs", type=int, default=os.cpu_count() or 2)
    p.add_argument("--chunk-size", type=int, default=50)
    p.add_argument("--n-focus", type=int, default=5)
    p.add_argument("--focus", nargs="*", default=[], help="author_id of extra focus creators")
    p.add_argument("--skip-shap", action="store_true")
    p.add_argument("--refit", action="store_true", help="ignore the cached model")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t_all = time.time()
    cfg = load_config(args.config)
    pc = cfg.get("per_creator") or {}
    k_offset = float(pc.get("k_offset", 5))
    n_shuffles = int(pc.get("n_shuffles", 3))
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out = Path("results")
    out.mkdir(exist_ok=True)

    base, base_groups = fe.load_base_table(cfg["paths"]["processed_dir"])
    groups = args.groups or list(pc.get("groups", pcr.CANDIDATE_GROUPS))
    missing = [g for g in groups if g != "emotions" and g not in base_groups]
    if missing:
        logger.warning("Not in data/processed, skipped: %s", missing)
        groups = [g for g in groups if g not in missing]

    # ── fit (cached) ──
    files = {
        k: cache / f"final_{k}"
        for k in ("frame.parquet", "meta.json", "model.joblib", "rows.parquet", "X_test.parquet")
    }
    if not args.refit and all(f.exists() for f in files.values()):
        logger.info("Loading the cached final model from %s", cache)
        meta = json.loads(files["meta.json"].read_text(encoding="utf-8"))
        model = fm.FinalModel(
            pipe=joblib.load(files["model.joblib"]),
            features=meta["global_features"],
            frame=pd.read_parquet(files["frame.parquet"]),
            meta=meta,
            rows=pd.read_parquet(files["rows.parquet"]),
            X_test=pd.read_parquet(files["X_test.parquet"]),
        )
    else:
        model = fm.fit_final(cfg, base, base_groups, groups)
        model.frame.to_parquet(files["frame.parquet"], index=False)
        files["meta.json"].write_text(json.dumps(model.meta, indent=1), encoding="utf-8")
        model.rows.to_parquet(files["rows.parquet"], index=False)
        model.X_test.to_parquet(files["X_test.parquet"], index=False)
        joblib.dump(model.pipe, files["model.joblib"], compress=3)
    del base

    # ── test metrics ──
    step8 = json.loads(Path(args.step8).read_text()) if Path(args.step8).exists() else None
    alphas = fm.chosen_alphas(step8)
    verdicts = {v["variant"]: v["verdict_all_folds"] for v in (step8 or {}).get("verdicts", [])}
    summary, full = fm.test_metrics(model, alphas, k_offset, n_shuffles, cfg["seed"])
    summary["cv_verdict_step8"] = [
        verdicts.get(v.replace("global_RF+offset", ""), "") for v in summary.index
    ]
    summary.round(5).to_csv(out / "final_test_metrics.csv")
    print("\nTest split, one evaluation (relative target = log-views − creator's train median):")
    show = [
        "rmse",
        "r2",
        "rmse_trimmed",
        "auc_beats_median",
        "median_creator_spearman",
        "top25_hit_rate",
        "base_rate",
        "median_creator_abs_bias",
        "rmse_shuffled",
    ]
    print(summary[[c for c in show if c in summary.columns]].round(4).to_string())

    fr, rows = model.frame, model.rows
    va = fr["role"].eq("val").to_numpy()
    m0 = pcr.creator_corrections(
        (fr.loc[~va, "y"] - fr.loc[~va, "base"]).to_numpy(float),
        fr.loc[~va, "author_id"].to_numpy(),
        None,
        fr.loc[va, "author_id"].to_numpy(),
        None,
        k_offset=k_offset,
    )[0.0]
    preds = pd.DataFrame(
        {
            "video_id": rows.loc[va, "video_id"].to_numpy(),
            "author_id": fr.loc[va, "author_id"].to_numpy(),
            "y": fr.loc[va, "y"].to_numpy(),
            "pred_global": fr.loc[va, "base"].to_numpy(),
            "pred_offset": fr.loc[va, "base"].to_numpy() + m0,
        }
    )
    preds.to_parquet(out / "final_test_predictions.parquet", index=False)

    # ── reliability of personal advice: slopes on all train, checked on test ──
    rel_rows, rel_sum = [], []
    for g, cols in model.meta["groups"].items():
        if not cols:
            continue
        al = alphas.get(f"+{g}", 1000.0)
        rel, s = pcr.reliability(files["frame.parquet"], files["meta.json"], g, al, k_offset)
        rel.insert(0, "variant", f"+{g}")
        rel_rows.append(rel)
        rel_sum.append({**s, "cv_verdict_step8": verdicts.get(f"+{g}", "")})
        print(
            f"  reliability +{g:9s} alpha={al:g}: pairs {s['share_pairs_reliable']:.1%} "
            f"(null {s['share_pairs_reliable_null']:.1%}); test: better than offset "
            f"{s['val_share_better_with_advice']} with advice vs "
            f"{s['val_share_better_without_advice']} without"
        )
    reliability = pd.concat(rel_rows, ignore_index=True) if rel_rows else None
    if reliability is not None:
        reliability.round(5).to_csv(out / "per_creator_reliability_final.csv", index=False)

    res = {
        "n_train": int((~va).sum()),
        "n_test": int(va.sum()),
        "n_global_features": len(model.features),
        "global_features": model.features,
        "candidate_groups": model.meta["groups"],
        "rf_params": cfg["fe_eval"]["rf_params"],
        "alphas_from_step8": alphas,
        "k_offset": k_offset,
        "test_metrics": summary.reset_index().to_dict(orient="records"),
        "reliability_test": rel_sum,
    }

    # ── SHAP ──
    if not args.skip_shap:
        test_authors = rows.loc[va, "author_id"].reset_index(drop=True)
        rel_ok = (
            reliability[
                reliability["variant"].map(lambda v: verdicts.get(v) in ("personal", "weak_signal"))
            ]
            if reliability is not None and verdicts
            else reliability
        )
        by_str = {str(a): a for a in test_authors.unique()}
        extra = [by_str[x] for x in args.focus if x in by_str]
        focus = fm.focus_creators(rel_ok, test_authors, args.n_focus, extra=extra)
        pos = fm.shap_sample(test_authors, args.shap_rows, focus, seed=cfg["seed"])
        X = model.X_test.iloc[pos]
        logger.info(
            "SHAP on %d test videos (%d focus creators), %d jobs",
            len(X),
            len(focus),
            args.shap_jobs,
        )
        t0 = time.time()
        sv, base_value, err = fm.compute_shap(
            model.pipe, X, args.chunk_size, args.shap_jobs, cache / "shap"
        )
        logger.info("SHAP done in %.0fs, max additivity error %.2e", time.time() - t0, err)
        meta_cols = pd.DataFrame(
            {
                "video_id": preds["video_id"].iloc[pos].to_numpy(),
                "author_id": test_authors.iloc[pos].to_numpy(),
                "y": preds["y"].iloc[pos].to_numpy(),
                "pred": preds["pred_global"].iloc[pos].to_numpy(),
            }
        )
        pd.concat([meta_cols, sv.reset_index(drop=True)], axis=1).to_parquet(
            out / "shap_final_test.parquet", index=False
        )
        pd.concat(
            [meta_cols[["video_id", "author_id"]], X.reset_index(drop=True)], axis=1
        ).to_parquet(out / "shap_final_X.parquet", index=False)
        imp = fm.global_importance(sv, X)
        imp.round(6).to_csv(out / "shap_final_importance.csv", index=False)
        res["shap"] = {
            "n_rows": len(X),
            "focus_creators": [str(f) for f in focus],
            "base_value": base_value,
            "max_additivity_error": err,
            "seconds": round(time.time() - t0),
            "top10": imp.head(10)[["feature", "mean_abs_shap", "direction"]]
            .round(4)
            .to_dict(orient="records"),
        }
        print("\nGlobal SHAP importance (top 15):")
        print(imp.head(15).round(4).to_string())

    res["seconds"] = round(time.time() - t_all)
    (out / "final_test.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(f"\nDone in {res['seconds']}s -> results/final_test*.{{json,csv,parquet}}, shap_final_*")


if __name__ == "__main__":
    main()
