"""End-to-end pipeline: build processed data -> train global models -> evaluate on test.

Used by the CLI (``python -m creator_analytics build|train|evaluate``) and by
``make reproduce``. The split and the CV scheme come from the config:

- ``split.method: chrono_embargo`` — per-creator chronological split with an embargo
  (:func:`creator_analytics.data.chrono_split`);
- ``cv.method: chrono`` — expanding-window CV in time within each creator, with the
  same embargo (:func:`creator_analytics.models.make_chrono_cv_splits`), and the
  relative target re-centred on each fold's train rows;
- ``cv.preprocessing: per_fold`` — every fitted feature step (imputation, ``*_vs_creator``,
  top hashtags, rare categories, redundancy filter) is refitted on each fold's train
  part (:func:`cv_fold_data`); the final models use the features fitted on the full
  train split (``data/processed/features.parquet``).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from creator_analytics import features as fe
from creator_analytics.data import load_raw_table, prepare_dataset
from creator_analytics.evaluate import (
    compute_metrics,
    compute_per_creator_metrics,
    log_experiment,
    paired_comparison,
    save_metrics,
    update_leaderboard,
)
from creator_analytics.models import (
    FoldData,
    TrainedModel,
    make_chrono_cv_splits,
    make_cv_splits,
    search_lightgbm,
    search_random_forest,
    search_xgboost,
    trivial_creator_mean,
)
from creator_analytics.targets import add_targets

logger = logging.getLogger(__name__)

# name in leaderboard / experiments log ->
#   (model file, search function, n_iter config key, feature set)
# Feature set "main" = spec["features"]; any other name = config feature_sets.<name>.
GLOBAL_MODELS = {
    "B1_RF": ("B1_global_rf.joblib", search_random_forest, "n_iter_rf", "main"),
    "B2_XGB": ("B2_global_xgb.joblib", search_xgboost, "n_iter_xgb", "main"),
    "C1_global_LGBM": ("C1_global_lgbm.joblib", search_lightgbm, "n_iter_lgbm", "main"),
    "B1_RF_drift": ("B1_global_rf_drift.joblib", search_random_forest, "n_iter_rf", "drift"),
}
# trivial baselines, in leaderboard order
BASELINES = ["A1_zero", "A2_creator_mean", "A3_recent_median"]


def split_label(config: dict) -> str:
    return config["split"].get("method", "chrono_embargo")


def models_dir(config: dict) -> Path:
    return Path(config["paths"].get("models_dir", "models")) / split_label(config)


def predictions_path(config: dict) -> Path:
    return Path("results/predictions") / f"{split_label(config)}_predictions.parquet"


# ------------------------------------------------------------------ #
# build                                                                #
# ------------------------------------------------------------------ #


def roll_params(config: dict) -> dict:
    """Keyword arguments of :func:`targets.add_rolling_target` from ``config.target``."""
    t = config.get("target") or {}
    return {
        "n": t.get("roll_n", 10),
        "min_known": t.get("roll_min_known", 5),
        "lag_days": t.get("roll_lag_days", 14),
    }


def feature_params(config: dict, exclude_groups: list[str] | None = None) -> dict:
    """Keyword arguments of :func:`features.fit_transform_features` from the config."""
    feat_cfg = config["features"]
    return {
        "top_n_hashtags": feat_cfg["top_n_hashtags"],
        "rare_min_share": feat_cfg["rare_category_min_share"],
        "redundancy_threshold": feat_cfg["redundancy_threshold"],
        "keep_priority": list(feat_cfg.get("keep_priority") or []),
        "exclude_groups": list(
            (feat_cfg.get("exclude_groups") or []) if exclude_groups is None else exclude_groups
        ),
    }


def set_exclude_groups(config: dict, feature_set: str) -> list[str]:
    """``exclude_groups`` for a feature set: the main exclusions minus the set's groups."""
    main = list(config["features"].get("exclude_groups") or [])
    if feature_set == "main":
        return main
    added = set(config.get("feature_sets", {})[feature_set])
    return [g for g in main if g not in added]


def set_features(spec: dict, feature_set: str) -> list[str]:
    if feature_set == "main":
        return spec["features"]
    return spec["feature_sets"][feature_set]["features"]


def build_processed(config: dict) -> dict:
    """Raw tables -> split + targets + features -> ``data/processed``. Returns the spec."""
    raw, data_cfg = config["paths"]["raw_dir"], config["data"]
    videos = load_raw_table(raw, "videos")
    creator_daily = load_raw_table(raw, "creator_daily")
    engagement = load_raw_table(raw, "engagement_daily")

    df = prepare_dataset(
        videos,
        engagement,
        min_videos=data_cfg["min_videos_per_creator"],
        test_size=config["split"]["test_size"],
        seed=config["seed"],
        target_day=data_cfg["target_day"],
        split_method=split_label(config),
        embargo_days=config["split"].get("embargo_days", 14),
    )
    df = add_targets(df, engagement, day=data_cfg["target_day"], roll=roll_params(config))
    logger.info("Split: %s", df["split"].value_counts().to_dict())

    base, base_groups = fe.build_base_table(
        df,
        creator_daily,
        all_videos=videos,
        engagement=engagement,
        new_groups=config.get("new_groups"),
    )
    fe.save_base_table(base, base_groups, config["paths"]["processed_dir"])
    table, selection, extra = fe.fit_transform_features(base, base_groups, **feature_params(config))
    sets = {
        name: fe.select_features(
            table,
            {
                g: c
                for g, c in extra["all_groups"].items()
                if g not in set_exclude_groups(config, name)
            },
            config["features"]["redundancy_threshold"],
            list(config["features"].get("keep_priority") or []),
        )
        for name in config.get("feature_sets", {})
    }
    extra.pop("all_groups")
    spec = fe.save_feature_table(
        table,
        selection,
        config["paths"]["processed_dir"],
        feature_sets=sets,
        spec_extra={
            "target_day": data_cfg["target_day"],
            "main_target": "target_rel",
            "seed": config["seed"],
            "split": dict(config["split"]),
            "min_videos_per_creator": data_cfg["min_videos_per_creator"],
            "new_groups": config.get("new_groups") or {},
            **extra,
        },
    )
    logger.info("Saved %d videos x %d features", spec["n_videos"], len(spec["features"]))
    return spec


# ------------------------------------------------------------------ #
# train                                                                #
# ------------------------------------------------------------------ #


def load_processed(config: dict) -> tuple[pd.DataFrame, dict]:
    data, spec = fe.load_feature_table(config["paths"]["processed_dir"])
    return data, spec


def cv_folds_for(config: dict, train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """CV folds over the train rows, as configured in ``cv``."""
    cv_cfg = config["cv"]
    if cv_cfg.get("method", "chrono") == "chrono":
        return make_chrono_cv_splits(
            train["author_id"],
            train["create_dt"],
            n_splits=cv_cfg["n_splits"],
            val_frac=cv_cfg.get("val_frac", 0.1),
            embargo_days=cv_cfg.get("embargo_days", 14),
        )
    return make_cv_splits(train["author_id"], n_splits=cv_cfg["n_splits"], seed=config["seed"])


def cv_fold_data(
    config: dict, train: pd.DataFrame, exclude_groups: list[str] | None = None
) -> list[FoldData]:
    """CV folds of :func:`cv_folds_for` with features refitted on each fold's train part.

    ``train`` holds the train rows (``video_id`` in any order); the base table is
    aligned with it. ``exclude_groups`` overrides ``features.exclude_groups`` (the
    ablation uses ``[]`` to keep every candidate group).
    """
    base, base_groups = fe.load_base_table(config["paths"]["processed_dir"])
    base = base.set_index("video_id").loc[train["video_id"]].reset_index()
    params = feature_params(config, exclude_groups)
    folds = []
    for k, (tr, va) in enumerate(cv_folds_for(config, train)):
        X_tr, X_va, sel = fe.fold_feature_frames(base, base_groups, tr, va, **params)
        folds.append(FoldData(X_tr, X_va, tr, va, sel.groups))
        logger.info(
            "Fold %d: %d train / %d val rows, %d features",
            k + 1,
            len(tr),
            len(va),
            len(sel.features),
        )
    return folds


def recent_known_median(config: dict, video_ids: pd.Series) -> np.ndarray:
    """A3: median ``target_rel`` of the creator's last 10 known videos (0 without history).

    Known = published at least 14 days earlier (``features.known_history``); the baseline
    is the creator's train median, as in ``target_rel``.
    """
    base, _ = fe.load_base_table(config["paths"]["processed_dir"])
    a3 = (base["known_med10"] - base["creator_baseline"]).fillna(0.0)
    return video_ids.map(pd.Series(a3.to_numpy(), index=base["video_id"])).to_numpy(dtype=float)


def cv_for_training(
    config: dict, train: pd.DataFrame, exclude_groups: list[str] | None = None
) -> list[FoldData] | list[tuple[np.ndarray, np.ndarray]]:
    """Folds as configured: per-fold preprocessing (default) or index folds (``global``)."""
    if config["cv"].get("preprocessing", "per_fold") == "per_fold":
        return cv_fold_data(config, train, exclude_groups)
    return cv_folds_for(config, train)


def train_models(config: dict) -> dict:
    """Tune and fit the global models on the train split; save models and test predictions.

    Each model uses its feature set (``GLOBAL_MODELS``); CV folds are built once per set.
    """
    data, spec = load_processed(config)
    feats = spec["features"]
    train = data[data["split"].eq("train")].reset_index(drop=True)
    test = data[data["split"].eq("test")].reset_index(drop=True)
    y_train, auth_train = train["target_rel"], train["author_id"]
    fold_cache = {"main": cv_for_training(config, train)}
    folds = fold_cache["main"]
    tune = config.get("tuning", {})
    target_abs = train["target_abs"] if config["cv"].get("method") == "chrono" else None
    logger.info(
        "Train %d / test %d videos, %d features, %d CV folds (%s, %s preprocessing)",
        len(train),
        len(test),
        len(feats),
        len(folds),
        config["cv"].get("method"),
        config["cv"].get("preprocessing", "per_fold"),
    )

    out_dir = models_dir(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = pd.DataFrame(
        {"video_id": test["video_id"], "author_id": test["author_id"], "y_true": test["target_rel"]}
    )
    preds["A1_zero"] = 0.0
    _, preds["A2_creator_mean"] = trivial_creator_mean(
        y_train, auth_train, test["target_rel"], test["author_id"]
    )
    preds["A3_recent_median"] = recent_known_median(config, test["video_id"])

    info = {}
    for name, (fname, search, n_iter_key, fset) in GLOBAL_MODELS.items():
        if fset not in fold_cache:
            fold_cache[fset] = cv_for_training(config, train, set_exclude_groups(config, fset))
        feats = set_features(spec, fset)
        X_train = train[feats]
        logger.info("Tuning %s on %d features (%s) …", name, len(feats), fset)
        t0 = time.time()
        kwargs = {"cv": fold_cache[fset], "target_abs": target_abs, "seed": config["seed"]}
        kwargs["n_iter"] = tune.get(n_iter_key, 15)
        if search is search_random_forest:
            kwargs["subsample_n"] = tune.get("rf_subsample_n", 50_000)
        model = search(X_train, y_train, auth_train, **kwargs)
        elapsed = time.time() - t0
        model.save(out_dir / fname)
        preds[name] = model.predict(test[feats])
        info[name] = {
            "cv_rmse": model.cv_rmse,
            "params": model.params,
            "train_time_s": elapsed,
            "feature_set": fset,
            "n_features": len(feats),
        }
        logger.info("%s CV RMSE=%.4f  (%.0fs)  %s", name, model.cv_rmse, elapsed, model.params)

    path = predictions_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(path, index=False)
    (out_dir / "training_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


# ------------------------------------------------------------------ #
# evaluate                                                             #
# ------------------------------------------------------------------ #


def evaluate_models(config: dict, today: str | None = None) -> pd.DataFrame:
    """Test metrics for A1/A2/B1/B2/C1 -> leaderboard, experiments log, metrics.json."""
    import datetime

    today = today or datetime.date.today().isoformat()
    split = split_label(config)
    preds = pd.read_parquet(predictions_path(config))
    info_path = models_dir(config) / "training_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    y, auth = preds["y_true"], preds["author_id"]
    names = [*BASELINES, *GLOBAL_MODELS]
    spec = load_processed(config)[1]

    rows = []
    for name in names:
        p = preds[name].to_numpy()
        m = compute_metrics(y, p)
        pc = compute_per_creator_metrics(y, pd.Series(p, index=y.index), auth)
        vs_b2 = paired_comparison(y, p, preds["B2_XGB"], auth, name, "B2_XGB")
        vs_zero = paired_comparison(y, p, preds["A1_zero"], auth, name, "A1_zero")
        rows.append(
            {
                "split": split,
                "model": name,
                "rmse": m["rmse"],
                "mae": m["mae"],
                "r2": m["r2"],
                "spearman": m["spearman"],
                "median_creator_spearman": float(pc["spearman"].median()),
                "cv_rmse": info.get(name, {}).get("cv_rmse"),
                "train_time_s": info.get(name, {}).get("train_time_s", 0.0),
                "vs_B2_diff": vs_b2["rmse_diff"],
                "vs_B2_p": vs_b2["wilcoxon_pvalue"] if name != "B2_XGB" else np.nan,
                "vs_B2_win": vs_b2["win_rate_a"],
                "vs_zero_diff": vs_zero["rmse_diff"],
                "vs_zero_p": vs_zero["wilcoxon_pvalue"] if name != "A1_zero" else np.nan,
                "nan_preds": int(np.isnan(p).sum()),
            }
        )
        log_experiment(
            config["paths"]["experiments_log"],
            name=name,
            date=today,
            features=(
                "none"
                if name in BASELINES
                else f"{len(set_features(spec, GLOBAL_MODELS[name][3]))} global"
                + ("" if GLOBAL_MODELS[name][3] == "main" else f" ({GLOBAL_MODELS[name][3]})")
            ),
            model=name,
            params=info.get(name, {}).get("params", {}),
            cv_rmse=info.get(name, {}).get("cv_rmse"),
            test_metrics=m,
            train_time_s=info.get(name, {}).get("train_time_s"),
            comparison=None if name == "B2_XGB" else vs_b2,
            comment=(
                f"{config['cv'].get('method')} CV, "
                f"{config['cv'].get('preprocessing', 'per_fold')} preprocessing; CI/win rate vs B2"
            ),
            split=split,
        )

    board = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    board.insert(0, "rank", np.arange(1, len(board) + 1))
    update_leaderboard(config["paths"].get("leaderboard", "results/leaderboard.csv"), board)
    save_metrics(
        {f"{split}/{r['model']}_test_rmse": r["rmse"] for r in rows}
        | {f"{split}/{r['model']}_test_spearman": r["spearman"] for r in rows},
        config["paths"]["metrics"],
    )
    return board


def load_model(config: dict, name: str) -> TrainedModel:
    return TrainedModel.load(models_dir(config) / GLOBAL_MODELS[name][0])
