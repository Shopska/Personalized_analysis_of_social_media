"""Model training — global families A–C2.

Design constraints
------------------
- search_* functions NEVER receive X_test / y_test — test isolation by signature.
- CV folds are passed in as ``cv``. The main pipeline uses
  :func:`make_chrono_cv_splits` (expanding window in time within each creator, with
  an embargo); without ``cv`` the old random StratifiedKFold by author_id is used.
- A fold is either an index pair into ``X_train`` (features fitted once on the whole
  train split) or a :class:`FoldData` whose feature matrices were fitted on that fold's
  train part only (:func:`creator_analytics.features.fold_feature_frames`). The main
  pipeline uses :class:`FoldData`.
- With ``target_abs``, each fold's relative target is re-centred on that fold's train
  rows (:func:`fold_relative_target`), so validation outcomes never leak into the
  creator baseline used for training.
- XGBoost / LightGBM use early stopping on the CV val fold, not on test data.
- B1 (Global RF): each fold's train part is subsampled to ``subsample_n`` rows for the
  search; the final model is retrained on the full train set using the best params.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBRegressor

logger = logging.getLogger(__name__)

META_COLS: list[str] = [
    "video_id",
    "author_id",
    "split",
    "create_dt",
    "target_abs",
    "target_rel",
    "creator_baseline",
]
VS_CREATOR_SUFFIX = "_vs_creator"


# ------------------------------------------------------------------ #
# Data preparation                                                     #
# ------------------------------------------------------------------ #


def prepare_X(
    df: pd.DataFrame,
    drop_vs_creator: bool = False,
) -> pd.DataFrame:
    """Drop meta columns; optionally drop *_vs_creator features.

    All remaining columns are numeric (float/int) — the new pipeline
    one-hot encodes categoricals and imputes NaN during feature engineering.

    drop_vs_creator=True for per-creator models: within one creator the
    *_vs_creator features are (base_feature - creator_constant), i.e. a
    shifted copy of the base feature that adds no information.
    """
    drop = [c for c in META_COLS if c in df.columns]
    X = df.drop(columns=drop)
    if drop_vs_creator:
        vs_cols = [c for c in X.columns if c.endswith(VS_CREATOR_SUFFIX)]
        X = X.drop(columns=vs_cols)
    return X.copy()


# ------------------------------------------------------------------ #
# CV splits                                                            #
# ------------------------------------------------------------------ #


def make_cv_splits(
    author_ids: pd.Series,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """StratifiedKFold by author_id → (train_idx, val_idx) list."""
    author_enc = LabelEncoder().fit_transform(author_ids)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.arange(len(author_ids)), author_enc))


def make_chrono_cv_splits(
    author_ids: pd.Series,
    times: pd.Series,
    n_splits: int = 4,
    val_frac: float = 0.1,
    embargo_days: int = 14,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window CV in time within each creator, with an embargo.

    Each creator's (train) videos are ranked by publish time. Fold ``k`` validates on
    the creator's videos with rank in ``(1 - (n_splits - k) * val_frac,
    1 - (n_splits - k - 1) * val_frac]`` and trains on earlier videos published at least
    ``embargo_days`` before the creator's first validation video. The last fold
    validates on the creator's latest ``val_frac``, mirroring the test split.
    """
    a = pd.Series(np.asarray(author_ids))
    t = pd.Series(pd.to_datetime(np.asarray(times)))
    rank = t.groupby(a).rank(method="first", pct=True).to_numpy()
    splits = []
    for k in range(n_splits):
        lo = round(1 - (n_splits - k) * val_frac, 10)
        hi = round(lo + val_frac, 10)
        val = (rank > lo) & (rank <= hi)
        first_val = t[val].groupby(a[val]).min()
        cutoff = a.map(first_val) - pd.Timedelta(days=embargo_days)
        tr = (rank <= lo) & (t <= cutoff).to_numpy()
        splits.append((np.flatnonzero(tr), np.flatnonzero(val)))
    return splits


def fold_relative_target(
    target_abs: np.ndarray | pd.Series, author_ids: pd.Series, train_idx: np.ndarray
) -> np.ndarray:
    """``target_abs`` minus the creator's median over ``train_idx`` rows (all rows).

    Creators without rows in ``train_idx`` fall back to the global median of those rows.
    """
    ta = np.asarray(target_abs, dtype=float)
    a = pd.Series(np.asarray(author_ids))
    med = pd.Series(ta[train_idx]).groupby(a.iloc[train_idx].to_numpy()).median()
    base = a.map(med).fillna(float(np.median(ta[train_idx]))).to_numpy()
    return ta - base


@dataclass
class FoldData:
    """One CV fold with its own feature matrices.

    ``X_train`` / ``X_val`` were built with every fitted preprocessing step fitted on the
    fold's train rows only; ``train_idx`` / ``val_idx`` are positions in the train split
    (for the target and author ids). Columns can differ between folds (top hashtags,
    category levels, redundancy filter).
    """

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    train_idx: np.ndarray
    val_idx: np.ndarray
    groups: dict[str, list[str]] = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return list(self.X_train.columns)


CVSpec = list[tuple[np.ndarray, np.ndarray]] | list[FoldData]


def _cv_folds(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    author_ids_train: pd.Series,
    n_splits: int,
    seed: int,
    cv: CVSpec | None,
    target_abs: pd.Series | None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """(X_fold_train, y_fold_train, X_val, y_val) arrays for every fold."""
    splits = cv if cv is not None else make_cv_splits(author_ids_train, n_splits, seed)
    y_arr = np.asarray(y_train, dtype=float)
    X_arr = None
    out = []
    for fold in splits:
        if isinstance(fold, FoldData):
            tr_idx, val_idx = fold.train_idx, fold.val_idx
            X_tr = fold.X_train.to_numpy(dtype=np.float32)
            X_va = fold.X_val.to_numpy(dtype=np.float32)
        else:
            tr_idx, val_idx = fold
            if X_arr is None:
                X_arr = X_train.to_numpy(dtype=float)
            X_tr, X_va = X_arr[tr_idx], X_arr[val_idx]
        y_fold = (
            y_arr
            if target_abs is None
            else fold_relative_target(target_abs, author_ids_train, tr_idx)
        )
        out.append((X_tr, y_fold[tr_idx], X_va, y_fold[val_idx]))
    return out


# ------------------------------------------------------------------ #
# Model containers                                                     #
# ------------------------------------------------------------------ #


@dataclass
class TrainedModel:
    """A fitted model with optional preprocessing step and predict()."""

    model: Any  # sklearn Pipeline or raw estimator
    cv_rmse: float
    params: dict
    feature_names: list[str] = field(default_factory=list)
    model_name: str = ""
    preprocessor: Any = None  # kept for backward compat; None = already in model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xa = X[self.feature_names]
        if self.preprocessor is not None:
            return self.model.predict(self.preprocessor.transform(Xa))
        if getattr(self.model, "feature_names_in_", None) is None:
            Xa = Xa.to_numpy(dtype=float)  # fitted on arrays (all search_* functions)
        return self.model.predict(Xa)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "TrainedModel":
        return joblib.load(path)


# ------------------------------------------------------------------ #
# Trivial baselines (A)                                                #
# ------------------------------------------------------------------ #


def trivial_zero_rmse(y_test: pd.Series) -> float:
    """RMSE of always predicting 0 (= creator train median on relative target)."""
    return float(np.sqrt(mean_squared_error(y_test, np.zeros(len(y_test)))))


def trivial_creator_mean(
    y_train: pd.Series,
    author_ids_train: pd.Series,
    y_test: pd.Series,
    author_ids_test: pd.Series,
) -> tuple[float, np.ndarray]:
    """RMSE of predicting per-creator train mean. Returns (rmse, predictions)."""
    train_means = y_train.groupby(author_ids_train).mean()
    global_mean = float(y_train.mean())
    y_pred = author_ids_test.map(train_means).fillna(global_mean).values
    return float(np.sqrt(mean_squared_error(y_test, y_pred))), y_pred


# ------------------------------------------------------------------ #
# B1: Global Random Forest                                             #
# ------------------------------------------------------------------ #


def _rf_pipeline(params: dict, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(n_jobs=-1, random_state=seed, **params)),
        ]
    )


def search_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    author_ids_train: pd.Series,
    n_splits: int = 5,
    seed: int = 42,
    n_iter: int = 30,
    subsample_n: int | None = 50_000,
    n_folds_search: int | None = 3,
    cv: CVSpec | None = None,
    target_abs: pd.Series | None = None,
) -> TrainedModel:
    """Random search for global RF; test data is NOT a parameter.

    For speed, each fold's train part is subsampled to ``subsample_n`` rows (validation
    uses the whole val fold). Without ``cv``, ``n_folds_search`` random folds are used.
    The final model is refitted on the full ``X_train``.
    """
    rng = np.random.RandomState(seed)
    n_folds = n_folds_search if n_folds_search is not None else n_splits
    folds = _cv_folds(X_train, y_train, author_ids_train, n_folds, seed, cv, target_abs)
    X_arr = X_train.to_numpy(dtype=float)

    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 8, 15, 25],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5],
        "max_features": [0.3, 0.5, 0.7, "sqrt"],
    }
    best_cv_rmse, best_params = np.inf, {}
    for i, params in enumerate(ParameterSampler(param_dist, n_iter, random_state=seed)):
        fold_rmses = []
        for X_tr, y_tr, X_va, y_va in folds:
            if subsample_n is not None and len(y_tr) > subsample_n:
                rows = rng.choice(len(y_tr), size=subsample_n, replace=False)
                X_tr, y_tr = X_tr[rows], y_tr[rows]
            pipe = _rf_pipeline(params, seed).fit(X_tr, y_tr)
            pred = pipe.predict(X_va)
            fold_rmses.append(float(np.sqrt(mean_squared_error(y_va, pred))))
        cv_rmse = float(np.mean(fold_rmses))
        logger.info("RF iter %d/%d  RMSE=%.4f  %s", i + 1, n_iter, cv_rmse, params)
        if cv_rmse < best_cv_rmse:
            best_cv_rmse, best_params = cv_rmse, dict(params)

    final_pipe = _rf_pipeline(best_params, seed).fit(X_arr, np.asarray(y_train, dtype=float))
    return TrainedModel(
        model=final_pipe,
        cv_rmse=best_cv_rmse,
        params=best_params,
        feature_names=list(X_train.columns),
        model_name="RandomForest",
    )


# ------------------------------------------------------------------ #
# B2: Global XGBoost                                                   #
# ------------------------------------------------------------------ #


def search_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    author_ids_train: pd.Series,
    n_splits: int = 5,
    seed: int = 42,
    n_iter: int = 30,
    exclude_cols: list[str] | None = None,
    cv: CVSpec | None = None,
    target_abs: pd.Series | None = None,
) -> TrainedModel:
    """Random search for global XGBoost with per-fold early stopping.

    Early stopping uses the CV val fold — NOT test data.
    """
    if exclude_cols:
        X_train = X_train.drop(columns=[c for c in exclude_cols if c in X_train.columns])

    X_arr = X_train.values.astype(float)
    folds = _cv_folds(X_train, y_train, author_ids_train, n_splits, seed, cv, target_abs)
    rng = np.random.RandomState(seed)

    best_cv_rmse = np.inf
    best_params: dict = {}
    best_n_rounds = 300

    for i in range(n_iter):
        params = {
            "max_depth": int(rng.choice([3, 4, 5, 6])),
            "learning_rate": float(rng.choice([0.05, 0.07, 0.1, 0.15, 0.2])),
            "subsample": float(round(rng.uniform(0.6, 1.0), 2)),
            "colsample_bytree": float(round(rng.uniform(0.5, 1.0), 2)),
            "reg_alpha": float(rng.choice([0.0, 0.1, 0.5, 1.0])),
            "reg_lambda": float(round(rng.uniform(0.5, 2.0), 2)),
            "min_child_weight": int(rng.choice([1, 3, 5, 10])),
        }
        fold_rmses: list[float] = []
        fold_rounds: list[int] = []
        for X_tr, y_tr, X_va, y_va in folds:
            mdl = XGBRegressor(
                **params,
                n_estimators=1500,
                tree_method="hist",
                early_stopping_rounds=50,
                eval_metric="rmse",
                random_state=seed,
            )
            mdl.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            preds = mdl.predict(X_va)
            fold_rmses.append(float(np.sqrt(mean_squared_error(y_va, preds))))
            fold_rounds.append(int(mdl.best_iteration))

        cv_rmse = float(np.mean(fold_rmses))
        mean_rounds = int(np.mean(fold_rounds))
        logger.info(
            "XGB iter %d/%d  RMSE=%.4f  rounds=%d",
            i + 1,
            n_iter,
            cv_rmse,
            mean_rounds,
        )
        if cv_rmse < best_cv_rmse:
            best_cv_rmse = cv_rmse
            best_params = params.copy()
            best_n_rounds = mean_rounds + 50

    final_model = XGBRegressor(
        **best_params,
        n_estimators=best_n_rounds,
        tree_method="hist",
        random_state=seed,
    )
    final_model.fit(X_arr, np.asarray(y_train, dtype=float))

    suffix = "_no_follower" if exclude_cols else "_with_follower"
    return TrainedModel(
        model=final_model,
        cv_rmse=best_cv_rmse,
        params={**best_params, "n_estimators": best_n_rounds},
        feature_names=list(X_train.columns),
        model_name="XGBoost" + suffix,
    )


# ------------------------------------------------------------------ #
# C1: Global LightGBM                                                  #
# ------------------------------------------------------------------ #


def search_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    author_ids_train: pd.Series,
    n_splits: int = 5,
    seed: int = 42,
    n_iter: int = 30,
    cv: CVSpec | None = None,
    target_abs: pd.Series | None = None,
) -> TrainedModel:
    """Random search for global LightGBM with per-fold early stopping."""
    import lightgbm as lgb

    X_arr = X_train.values.astype(float)
    folds = _cv_folds(X_train, y_train, author_ids_train, n_splits, seed, cv, target_abs)
    rng = np.random.RandomState(seed)

    best_cv_rmse = np.inf
    best_params: dict = {}
    best_n_rounds = 300

    for i in range(n_iter):
        params = {
            "num_leaves": int(rng.choice([31, 63, 127, 255])),
            "max_depth": int(rng.choice([-1, 4, 6, 8])),
            "learning_rate": float(rng.choice([0.05, 0.07, 0.1, 0.15])),
            "subsample": float(round(rng.uniform(0.6, 1.0), 2)),
            "colsample_bytree": float(round(rng.uniform(0.5, 1.0), 2)),
            "reg_alpha": float(rng.choice([0.0, 0.1, 0.5, 1.0])),
            "reg_lambda": float(round(rng.uniform(0.5, 2.0), 2)),
            "min_child_samples": int(rng.choice([5, 10, 20, 50])),
        }
        fold_rmses: list[float] = []
        fold_rounds: list[int] = []
        for X_tr, y_tr, X_va, y_va in folds:
            mdl = lgb.LGBMRegressor(**params, n_estimators=1500, random_state=seed, verbose=-1)
            mdl.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)],
            )
            preds = mdl.predict(X_va)
            fold_rmses.append(float(np.sqrt(mean_squared_error(y_va, preds))))
            fold_rounds.append(int(mdl.best_iteration_))

        cv_rmse = float(np.mean(fold_rmses))
        mean_rounds = int(np.mean(fold_rounds))
        logger.info("LGBM iter %d/%d  RMSE=%.4f  rounds=%d", i + 1, n_iter, cv_rmse, mean_rounds)
        if cv_rmse < best_cv_rmse:
            best_cv_rmse = cv_rmse
            best_params = params.copy()
            best_n_rounds = mean_rounds + 50

    final_model = lgb.LGBMRegressor(
        **best_params,
        n_estimators=best_n_rounds,
        random_state=seed,
        verbose=-1,
    )
    final_model.fit(X_arr, np.asarray(y_train, dtype=float))
    return TrainedModel(
        model=final_model,
        cv_rmse=best_cv_rmse,
        params={**best_params, "n_estimators": best_n_rounds},
        feature_names=list(X_train.columns),
        model_name="LightGBM",
    )


# ------------------------------------------------------------------ #
# C2: Global Ridge                                                      #
# ------------------------------------------------------------------ #


def train_ridge(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    author_ids_train: pd.Series,
    n_splits: int = 5,
    seed: int = 42,
    alphas: list[float] | None = None,
) -> TrainedModel:
    """Global Ridge with CV alpha selection."""
    from sklearn.linear_model import RidgeCV

    if alphas is None:
        alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

    cv_splits = make_cv_splits(author_ids_train, n_splits=n_splits, seed=seed)

    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
            ("ridge", RidgeCV(alphas=alphas, cv=cv_splits, scoring="neg_mean_squared_error")),
        ]
    )
    pipe.fit(X_train, y_train)

    ridge_cv = pipe.named_steps["ridge"]
    best_alpha = float(ridge_cv.alpha_)
    cv_rmse = float(np.sqrt(-ridge_cv.best_score_))

    return TrainedModel(
        model=pipe,
        cv_rmse=cv_rmse,
        params={"alpha": best_alpha},
        feature_names=list(X_train.columns),
        model_name="Ridge",
    )
