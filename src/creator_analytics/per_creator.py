"""Plan step 8: per-creator corrections on top of the global RF (two-stage model).

Question: do the feature groups that did not help the **global** RF (hooks, trends,
form, emotions, timing) help **individual creators**? A group can matter for every
creator but with different signs, and then it cancels out in one global model.

Method (fixed before running):

1. **Global RF** (step-0 features + ``follower_growth``, minus the groups dropped by
   the step-7 ablation; ``fe_eval.rf_params``) on each chronological CV fold. Train rows get **out-of-bag** predictions
   (``oob_score=True``): an in-sample RF prediction almost reproduces the train target,
   so its residuals would be ~0 and stage 2 would have nothing to learn from.
2. **Residuals** ``r = y − global prediction`` (OOB on train, ordinary predict on val).
3. **Per creator**, on the creator's train rows of the fold:

   - ``M0``: offset only, ``sum(r) / (n + k_offset)`` (shrunk to 0 for small creators);
   - ``M_g``: offset + ridge slopes on group *g*, features standardised within the
     creator; one ``alpha`` for everyone, so creators with few videos stay close to the
     global model (partial pooling);
   - ``M_g_shuffled``: the same, with the group's rows permuted within the creator's
     train rows (the null: as many free parameters, no real signal).

4. **Verdict per group** (all folds): ``personal`` if M_g beats M0 **and** beats its
   shuffled copy in RMSE in every fold; ``weak_signal`` if it only beats the shuffled
   copy in every fold; ``no`` otherwise. Without the shuffled control about half of
   the creators "improve" by chance, so the share of improved creators alone proves
   nothing.

``alpha`` is chosen per group on fold 1 (lowest RMSE of M_g); the verdict is reported on
all folds and, stricter, on folds 2..K only.

The test split is never touched. Stage 1 is the slow part (a few minutes per fold); its
output is cached per fold (``cache_dir``), so stage 2 can be re-run in seconds and an
interrupted run resumes from the last finished fold.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from creator_analytics.fe_eval import EMOTION_FEATURE_PREFIXES
from creator_analytics.models import FoldData, fold_relative_target

logger = logging.getLogger(__name__)

CANDIDATE_GROUPS = ("hooks", "trends", "form", "emotions", "timing")
# passed step 6: in the global model
GLOBAL_EXTRA_GROUPS = ("follower_growth",)
# dropped by the step-7 ablation (results/fe_step7.json); config per_creator
GLOBAL_DROP_GROUPS = ("timing", "transcript", "hashtags")
# NB16 run 1 used 3..300 and 300 won for every group, so the grid goes further now
ALPHAS = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
CLIP_Z = 5.0  # standardised val features are clipped to ±5 (no wild extrapolation)


# ── Columns ───────────────────────────────────────────────────────────────────


def candidate_columns(fold: FoldData, group: str) -> list[str]:
    """Columns of ``group`` that survived the fold's selection.

    ``emotions`` = the group's own columns (the six raw scores ``anger`` … ``fear``)
    plus everything matched by prefix, as in ``fe_eval`` (``emotion_*``,
    ``emotion_max_vs_creator``, ``dominant_emotion_*`` dummies). Before this fix the
    raw scores were matched by neither and stayed in the global RF.
    """
    cols = list(fold.X_train.columns)
    if group == "emotions":
        own = set(fold.groups.get("emotions", []))
        return [c for c in cols if c in own or c.startswith(EMOTION_FEATURE_PREFIXES)]
    keep = set(fold.groups.get(group, []))
    return [c for c in cols if c in keep]


def split_fold_columns(
    fold: FoldData, groups: Iterable[str] = CANDIDATE_GROUPS
) -> tuple[list[str], dict[str, list[str]]]:
    """``(global_features, {group: columns})``: candidate groups are kept out of the RF."""
    cand = {g: candidate_columns(fold, g) for g in groups}
    taken = {c for cols in cand.values() for c in cols}
    return [c for c in fold.X_train.columns if c not in taken], cand


def build_exclude_groups(
    config: dict, groups: Iterable[str] = CANDIDATE_GROUPS
) -> list[str]:
    """Groups left out of the fold build.

    Main ``features.exclude_groups`` minus the groups this step needs, plus the groups
    the step-7 ablation dropped from the global model (``per_creator.global_drop_groups``)
    unless a dropped group is itself a candidate (``timing``: dropped globally, but
    "when to post" may still differ between creators).
    """
    need = set(groups) | set(GLOBAL_EXTRA_GROUPS)
    pc = config.get("per_creator") or {}
    drop = pc.get("global_drop_groups", GLOBAL_DROP_GROUPS)
    main = config["features"].get("exclude_groups") or []
    out = [g for g in main if g not in need]
    return out + [g for g in drop if g not in need and g not in out]


# ── Stage 1: global RF with OOB residuals ────────────────────────────────────


def fit_global_rf(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    rf_params: dict,
    seed: int = 42,
) -> tuple[Pipeline, np.ndarray]:
    """Fit the global RF (median imputation + RF); return ``(pipeline, oob_pred_train)``.

    A train row that happens to be in every bootstrap sample has no OOB prediction
    (sklearn gives NaN or 0 with a warning); it gets the in-sample prediction instead.
    """
    params = {**rf_params, "bootstrap": True, "oob_score": True}
    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(**params, n_jobs=-1, random_state=seed)),
        ]
    )
    pipe.fit(X_tr.to_numpy(), y_tr)
    oob = np.asarray(pipe.named_steps["rf"].oob_prediction_, dtype=float).ravel()
    bad = ~np.isfinite(oob)
    if bad.any():
        oob[bad] = pipe.predict(X_tr.to_numpy()[bad])
    return pipe, oob


def global_rf_oob(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    rf_params: dict,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the global RF; return ``(oob_pred_train, pred_val)`` (see :func:`fit_global_rf`)."""
    pipe, oob = fit_global_rf(X_tr, y_tr, rf_params, seed)
    return oob, pipe.predict(X_va.to_numpy())


def stage1_fold(
    fold: FoldData,
    k: int,
    train: pd.DataFrame,
    rf_params: dict,
    seed: int = 42,
    groups: Iterable[str] = CANDIDATE_GROUPS,
    return_model: bool = False,
):
    """One fold of stage 1 → a frame with everything stage 2 needs.

    Columns: ``role`` (train / val), ``author_id``, ``y`` (fold-relative target),
    ``base`` (global prediction: OOB on train), then the candidate columns. Also returns
    ``{group: columns}`` and the global feature list; with ``return_model`` also the
    fitted global pipeline (notebook 17 reuses this with the test split as the val rows).
    """
    feats, cand = split_fold_columns(fold, groups)
    y = fold_relative_target(train["target_abs"], train["author_id"], fold.train_idx)
    y_tr, y_va = y[fold.train_idx], y[fold.val_idx]
    t0 = time.time()
    pipe, oob = fit_global_rf(fold.X_train[feats], y_tr, rf_params, seed)
    pred = pipe.predict(fold.X_val[feats].to_numpy())
    logger.info(
        "Fold %d: global RF on %d features in %.0fs",
        k + 1,
        len(feats),
        time.time() - t0,
    )
    cand_cols = sorted({c for cols in cand.values() for c in cols})
    parts = []
    for role, X, idx, yy, bb in (
        ("train", fold.X_train, fold.train_idx, y_tr, oob),
        ("val", fold.X_val, fold.val_idx, y_va, pred),
    ):
        part = X[cand_cols].reset_index(drop=True).astype("float32")
        part.insert(0, "base", bb)
        part.insert(0, "y", yy)
        part.insert(0, "author_id", train["author_id"].iloc[idx].to_numpy())
        part.insert(0, "role", role)
        parts.append(part)
    meta = {"fold": k + 1, "global_features": feats, "groups": cand}
    frame = pd.concat(parts, ignore_index=True)
    return (frame, meta, pipe) if return_model else (frame, meta)


# ── Stage 2: per-creator ridge on the residuals ──────────────────────────────


def _creator_slices(authors: np.ndarray) -> dict:
    """``{author: positions}`` (stable order)."""
    codes, uniq = pd.factorize(authors)
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    return {uniq[codes[s[0]]]: s for s in np.split(order, bounds) if len(s)}


def creator_corrections(
    r_tr: np.ndarray,
    a_tr: np.ndarray,
    Z_tr: np.ndarray | None,
    a_va: np.ndarray,
    Z_va: np.ndarray | None,
    alphas: Iterable[float] = ALPHAS,
    k_offset: float = 5.0,
    shuffle_rng: np.random.Generator | None = None,
    return_coefs: bool = False,
):
    """Per-creator correction of the global prediction on the val rows.

    Returns ``{alpha: correction_val}`` (one array per alpha; with no ``Z`` only the
    offset, under the key ``0.0``) and, with ``return_coefs``, a long frame of the slopes
    (``author_id, alpha, feature_idx, coef``, on the standardised scale) plus the offsets.

    Slopes are fitted on the creator's centred residuals, so the offset (the creator's
    shrunk mean residual) carries the level and the slopes only the within-creator
    pattern. One eigendecomposition per creator serves every alpha.
    """
    alphas = [0.0] if Z_tr is None or Z_tr.shape[1] == 0 else [float(a) for a in alphas]
    out = {a: np.zeros(len(a_va)) for a in alphas}
    tr_s, va_s = _creator_slices(a_tr), _creator_slices(a_va)
    coef_rows, offsets = [], {}
    for author, iv in va_s.items():
        it = tr_s.get(author)
        if it is None or len(it) == 0:
            continue
        r = r_tr[it]
        n = len(r)
        offset = r.sum() / (n + k_offset)
        offsets[author] = offset
        for a in alphas:
            out[a][iv] = offset
        if alphas == [0.0] or n < 3:
            continue
        Z = Z_tr[it].astype(float)
        Zv = Z_va[iv].astype(float)
        if shuffle_rng is not None:
            Z = Z[shuffle_rng.permutation(n)]
        mu = np.nanmean(Z, axis=0)
        Z = np.where(np.isnan(Z), mu, Z)
        Zv = np.where(np.isnan(Zv), mu, Zv)
        sd = Z.std(axis=0)
        ok = np.isfinite(sd) & (sd > 1e-9)
        if not ok.any():
            continue
        Xs = (Z[:, ok] - mu[ok]) / sd[ok]
        Xv = np.clip((Zv[:, ok] - mu[ok]) / sd[ok], -CLIP_Z, CLIP_Z)
        lam, V = np.linalg.eigh(Xs.T @ Xs)
        proj = V.T @ (Xs.T @ (r - r.mean()))
        for a in alphas:
            beta = V @ (proj / (np.maximum(lam, 0.0) + a))
            out[a][iv] += Xv @ beta
            if return_coefs:
                for j, b in zip(np.flatnonzero(ok), beta):
                    coef_rows.append((author, a, int(j), float(b)))
    if not return_coefs:
        return out
    coefs = pd.DataFrame(
        coef_rows, columns=["author_id", "alpha", "feature_idx", "coef"]
    )
    return out, coefs, pd.Series(offsets, name="offset")


def _rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(e))))


def per_creator_rmse(
    err: np.ndarray, authors: np.ndarray, min_rows: int = 3
) -> pd.Series:
    s = pd.Series(np.square(err)).groupby(authors)
    m = s.mean()
    return np.sqrt(m[s.size() >= min_rows])


def business_metrics(
    y: np.ndarray, pred: np.ndarray, authors: np.ndarray, min_rows: int = 5
) -> dict:
    """Metrics that match the product question, on the val rows of one fold.

    ``y`` is the fold-relative target (log-views minus the creator's train median), so
    ``y > 0`` = the video beat the creator's usual level.

    - ``auc_beats_median``: AUC of ``pred`` for ``y > 0`` (0.5 = coin flip);
    - ``median_creator_spearman``: median over creators (≥ ``min_rows`` val videos) of the
      Spearman correlation between ``pred`` and ``y`` — does the model order one
      creator's videos right?
    - ``top25_hit_rate``: per creator, the quarter of val videos with the highest
      ``pred``; share of them that beat the creator's median (compare with
      ``base_rate``, the share of all val videos that do);
    - ``rmse_trimmed``: RMSE without the 1 % of videos with the largest ``|y|`` (viral
      outliers dominate the plain RMSE).
    """
    from sklearn.metrics import roc_auc_score

    y, pred = np.asarray(y, float), np.asarray(pred, float)
    hit = y > 0
    auc = float(roc_auc_score(hit, pred)) if 0 < hit.sum() < len(hit) else float("nan")
    df = pd.DataFrame({"a": authors, "y": y, "p": pred})
    n = df.groupby("a")["y"].transform("size")
    d = df[n >= min_rows].copy()
    d["ry"] = d.groupby("a")["y"].rank()
    d["rp"] = d.groupby("a")["p"].rank()
    g = d.groupby("a")
    d["cy"] = d["ry"] - g["ry"].transform("mean")
    d["cp"] = d["rp"] - g["rp"].transform("mean")
    num = (d["cy"] * d["cp"]).groupby(d["a"]).sum()
    den = np.sqrt(
        (d["cy"] ** 2).groupby(d["a"]).sum() * (d["cp"] ** 2).groupby(d["a"]).sum()
    )
    rho = (num / den.replace(0, np.nan)).dropna()
    k = np.maximum(1, np.round(df.groupby("a")["y"].transform("size") / 4))
    top = df.groupby("a")["p"].rank(ascending=False, method="first") <= k
    cut = np.quantile(np.abs(y), 0.99)
    keep = np.abs(y) <= cut
    return {
        "auc_beats_median": auc,
        "median_creator_spearman": float(rho.median()) if len(rho) else float("nan"),
        "top25_hit_rate": float(hit[top.to_numpy()].mean()),
        "base_rate": float(hit.mean()),
        "rmse_trimmed": _rmse((y - pred)[keep]),
    }


def score_fold(
    frame: pd.DataFrame,
    groups: dict[str, list[str]],
    alphas: Iterable[float] = ALPHAS,
    k_offset: float = 5.0,
    n_shuffles: int = 3,
    seed: int = 42,
    min_val_rows: int = 3,
) -> pd.DataFrame:
    """Stage 2 on one cached fold → one row per (variant, alpha).

    Variants: ``global`` (no correction), ``M0`` (offset), ``+g`` and ``+g_shuffled``
    for every group with columns, and ``+all`` (all candidate columns together).
    ``share_better_vs_M0``: share of creators (≥ ``min_val_rows`` val videos) whose val
    RMSE is lower than with M0.
    """
    tr, va = frame[frame["role"].eq("train")], frame[frame["role"].eq("val")]
    r_tr = (tr["y"] - tr["base"]).to_numpy(float)
    a_tr, a_va = tr["author_id"].to_numpy(), va["author_id"].to_numpy()
    y_va, b_va = va["y"].to_numpy(float), va["base"].to_numpy(float)
    rng = np.random.default_rng(seed)

    rows = []
    e_global = y_va - b_va
    m0 = creator_corrections(r_tr, a_tr, None, a_va, None, k_offset=k_offset)[0.0]
    e_m0 = e_global - m0
    pc_m0 = per_creator_rmse(e_m0, a_va, min_val_rows)
    rows.append(
        {"variant": "global", "alpha": np.nan, "rmse": _rmse(e_global)}
        | business_metrics(y_va, b_va, a_va)
    )
    rows.append(
        {"variant": "M0", "alpha": np.nan, "rmse": _rmse(e_m0)}
        | business_metrics(y_va, b_va + m0, a_va)
    )

    def add(name, corr_by_alpha, n_cols, null_of=None):
        for a, corr in corr_by_alpha.items():
            e = e_m0 - (corr - m0)  # corr already includes the offset
            pc = per_creator_rmse(e, a_va, min_val_rows)
            row = {
                "variant": name,
                "alpha": a,
                "rmse": _rmse(e),
                "n_cols": n_cols,
                "share_better_vs_M0": float((pc < pc_m0.loc[pc.index]).mean()),
                "null_of": null_of,
            }
            if null_of is None:  # the extra metrics only for real variants (speed)
                row |= business_metrics(y_va, b_va + corr, a_va)
            rows.append(row)

    all_cols = sorted({c for cols in groups.values() for c in cols})
    variants = {g: cols for g, cols in groups.items() if cols}
    if len(variants) > 1:
        variants["all"] = all_cols
    for g, cols in variants.items():
        Z_tr, Z_va = tr[cols].to_numpy(float), va[cols].to_numpy(float)
        real = creator_corrections(r_tr, a_tr, Z_tr, a_va, Z_va, alphas, k_offset)
        add(f"+{g}", real, len(cols))
        shuf = [
            creator_corrections(r_tr, a_tr, Z_tr, a_va, Z_va, alphas, k_offset, rng)
            for _ in range(n_shuffles)
        ]
        # average the null over shuffles: metrics of each shuffle, then the mean
        null_rows = []
        for s in shuf:
            before = len(rows)
            add(f"+{g}_shuffled", s, len(cols), null_of=f"+{g}")
            null_rows.extend(rows[before:])
            del rows[before:]
        nr = (
            pd.DataFrame(null_rows)
            .groupby(["variant", "alpha"], as_index=False)
            .agg(
                rmse=("rmse", "mean"),
                n_cols=("n_cols", "first"),
                share_better_vs_M0=("share_better_vs_M0", "mean"),
                null_of=("null_of", "first"),
            )
        )
        rows.extend(nr.to_dict(orient="records"))
    out = pd.DataFrame(rows)
    out["n_val"] = len(va)
    # R² on the val rows: share of the variance of the relative target explained
    out["var_y"] = float(np.var(y_va))
    out["r2"] = 1 - out["rmse"] ** 2 / out["var_y"]
    out["n_creators_scored"] = len(pc_m0)
    return out


# ── Verdicts ─────────────────────────────────────────────────────────────────


def choose_alpha(folds_table: pd.DataFrame, variant: str, on_fold: int = 1) -> float:
    t = folds_table[
        (folds_table["variant"] == variant) & (folds_table["fold"] == on_fold)
    ]
    return float(t.loc[t["rmse"].idxmin(), "alpha"])


def verdicts(folds_table: pd.DataFrame, alpha_fold: int = 1) -> pd.DataFrame:
    """One row per group variant at its chosen alpha, with fold-by-fold deltas.

    ``d_vs_M0`` = RMSE(M_g) − RMSE(M0); ``d_vs_null`` = RMSE(M_g) − RMSE(shuffled);
    ``excess_share`` = share of creators better than M0 minus the same share for the
    shuffled copy. Negative deltas / positive excess = the group helps.
    """
    ft = folds_table
    m0 = ft[ft["variant"] == "M0"].set_index("fold")["rmse"]
    glob = ft[ft["variant"] == "global"].set_index("fold")["rmse"]
    out = []
    names = [
        v
        for v in ft["variant"].unique()
        if v.startswith("+") and not v.endswith("_shuffled")
    ]
    folds = sorted(ft["fold"].unique())
    later = [f for f in folds if f != alpha_fold]
    for v in names:
        a = choose_alpha(ft, v, alpha_fold)
        real = ft[(ft["variant"] == v) & (ft["alpha"] == a)].set_index("fold")
        null = ft[(ft["variant"] == f"{v}_shuffled") & (ft["alpha"] == a)].set_index(
            "fold"
        )
        d0 = (real["rmse"] - m0).loc[folds]
        dn = (real["rmse"] - null["rmse"]).loc[folds]
        ex = (real["share_better_vs_M0"] - null["share_better_vs_M0"]).loc[folds]

        def verdict(fs, d0=d0, dn=dn):
            beats_null = bool((dn.loc[fs] < 0).all())
            if beats_null and bool((d0.loc[fs] < 0).all()):
                return "personal"
            return "weak_signal" if beats_null else "no"

        out.append(
            {
                "variant": v,
                "alpha": a,
                "n_cols": int(real["n_cols"].iloc[0]),
                "rmse_mean": float(real["rmse"].mean()),
                "alpha_at_grid_edge": a in (ft["alpha"].min(), ft["alpha"].max()),
                "d_vs_M0": d0.round(6).tolist(),
                "d_vs_null": dn.round(6).tolist(),
                "share_better_vs_M0": real["share_better_vs_M0"]
                .loc[folds]
                .round(3)
                .tolist(),
                "excess_share": ex.round(3).tolist(),
                "verdict_all_folds": verdict(folds),
                f"verdict_folds_without_{alpha_fold}": verdict(later)
                if later
                else None,
            }
        )
    summary = pd.DataFrame(out)
    summary.attrs["M0_vs_global"] = (m0 - glob).loc[folds].round(6).tolist()
    return summary


# ── Orchestration ────────────────────────────────────────────────────────────


def run(
    config: dict,
    train: pd.DataFrame,
    groups: Iterable[str] = CANDIDATE_GROUPS,
    cache_dir: str | Path = "data/interim/per_creator",
    fold_data_fn=None,
    alphas: Iterable[float] = ALPHAS,
    k_offset: float = 5.0,
    n_shuffles: int = 3,
    on_fold_done=None,
) -> dict:
    """Stage 1 (cached per fold) + stage 2 + verdicts. Returns a JSON-able summary.

    ``on_fold_done(path)`` is called after each fold's cache file is written (the
    notebook uses it to copy the file to Drive at once).
    """
    groups = list(groups)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ev, seed = config["fe_eval"], config["seed"]
    n_folds = config["cv"]["n_splits"]

    def cache(k):
        return cache_dir / f"fold{k + 1}.parquet", cache_dir / f"fold{k + 1}.json"

    todo = [k for k in range(n_folds) if not all(p.exists() for p in cache(k))]
    if todo:
        if fold_data_fn is None:
            from creator_analytics.pipeline import cv_fold_data as fold_data_fn
        logger.info(
            "Stage 1: building folds (cached: %d / %d)", n_folds - len(todo), n_folds
        )
        folds = fold_data_fn(config, train, build_exclude_groups(config, groups))
        for k in todo:
            frame, meta = stage1_fold(folds[k], k, train, ev["rf_params"], seed, groups)
            pq, js = cache(k)
            frame.to_parquet(pq, index=False)
            js.write_text(json.dumps(meta, indent=1), encoding="utf-8")
            if on_fold_done:
                on_fold_done(pq)
                on_fold_done(js)
            folds[k] = None  # free memory
        del folds

    tables, metas = [], []
    for k in range(n_folds):
        pq, js = cache(k)
        meta = json.loads(js.read_text(encoding="utf-8"))
        t = score_fold(
            pd.read_parquet(pq), meta["groups"], alphas, k_offset, n_shuffles, seed
        )
        t.insert(0, "fold", k + 1)
        tables.append(t)
        metas.append(meta)
    folds_table = pd.concat(tables, ignore_index=True)
    summary = verdicts(folds_table)
    return {
        "groups_cols_fold1": metas[0]["groups"],
        "n_global_features_per_fold": [len(m["global_features"]) for m in metas],
        "M0_vs_global_per_fold": summary.attrs["M0_vs_global"],
        "verdicts": summary.to_dict(orient="records"),
        "folds_table": folds_table,
    }


def coefficients(
    cache_file: str | Path,
    meta_file: str | Path,
    group: str,
    alpha: float,
    k_offset: float = 5.0,
) -> pd.DataFrame:
    """Per-creator slopes of ``group`` on one cached fold (use the last fold: most data).

    ``coef`` is on the creator's standardised scale: the change of the relative target
    (log-views vs the creator's median) for +1 SD of the feature *for that creator*.
    """
    frame = pd.read_parquet(cache_file)
    meta = json.loads(Path(meta_file).read_text(encoding="utf-8"))
    cols = (
        sorted({c for cs in meta["groups"].values() for c in cs})
        if group == "all"
        else meta["groups"][group]
    )
    tr, va = frame[frame["role"].eq("train")], frame[frame["role"].eq("val")]
    _, coefs, offsets = creator_corrections(
        (tr["y"] - tr["base"]).to_numpy(float),
        tr["author_id"].to_numpy(),
        tr[cols].to_numpy(float),
        va["author_id"].to_numpy(),
        va[cols].to_numpy(float),
        [alpha],
        k_offset,
        return_coefs=True,
    )
    coefs["feature"] = [cols[j] for j in coefs["feature_idx"]]
    n = tr.groupby("author_id").size().rename("n_train")
    return (
        coefs.drop(columns="feature_idx")
        .merge(n, left_on="author_id", right_index=True)
        .merge(offsets, left_on="author_id", right_index=True)
    )


# ── Which advice can be trusted? ─────────────────────────────────────────────


def reliability(
    cache_file: str | Path,
    meta_file: str | Path,
    group: str,
    alpha: float,
    k_offset: float = 5.0,
    n_null: int = 19,
    seed: int = 42,
    min_val_rows: int = 3,
) -> tuple[pd.DataFrame, dict]:
    """Per creator × feature: is the slope outside what shuffled data gives?

    For every creator the group's rows are permuted ``n_null`` times within the
    creator's train rows and the slopes refitted (same ``alpha``). A slope is
    ``reliable`` if its absolute value is larger than every shuffled one: a permutation
    test with p = 1 / (n_null + 1) = 0.05 for ``n_null = 19``.

    Checks returned in the summary:

    - ``share_pairs_reliable`` vs ``share_pairs_reliable_null`` — the same rule applied
      to one more shuffle that plays the role of the real data (≈ 5 % by design);
    - ``share_creators_with_advice`` (≥ 1 reliable feature) vs its null;
    - out-of-sample check on the fold's val rows: share of creators where the group
      beats the offset-only model, for creators **with** reliable advice vs **without**.
      If the filter works, the first share is higher.
    """
    frame = pd.read_parquet(cache_file)
    meta = json.loads(Path(meta_file).read_text(encoding="utf-8"))
    cols = meta["groups"][group]
    tr, va = frame[frame["role"].eq("train")], frame[frame["role"].eq("val")]
    r_tr = (tr["y"] - tr["base"]).to_numpy(float)
    a_tr, a_va = tr["author_id"].to_numpy(), va["author_id"].to_numpy()
    Z_tr, Z_va = tr[cols].to_numpy(float), va[cols].to_numpy(float)
    rng = np.random.default_rng(seed)

    def fit(shuffle):
        corr, coefs, _ = creator_corrections(
            r_tr,
            a_tr,
            Z_tr,
            a_va,
            Z_va,
            [alpha],
            k_offset,
            shuffle_rng=rng if shuffle else None,
            return_coefs=True,
        )
        return corr[float(alpha)], coefs.set_index(["author_id", "feature_idx"])["coef"]

    corr_real, real = fit(False)
    nulls = pd.concat([fit(True)[1] for _ in range(n_null + 1)], axis=1).abs()
    fake = nulls.iloc[:, 0]  # one shuffle plays "real": the false-positive rate
    null_max = nulls.iloc[:, 1:].max(axis=1)
    p = (1 + nulls.iloc[:, 1:].ge(real.abs(), axis=0).sum(axis=1)) / (n_null + 1)

    # reliable_null: the same rule on one more shuffle — what "reliable" looks like by chance
    out = pd.DataFrame(
        {
            "coef": real,
            "p_value": p,
            "reliable": real.abs() > null_max,
            "reliable_null": (fake > null_max).reindex(real.index, fill_value=False),
        }
    ).reset_index()
    out["feature"] = [cols[j] for j in out["feature_idx"]]
    n_train = tr.groupby("author_id").size().rename("n_train")
    out = out.drop(columns="feature_idx").merge(
        n_train, left_on="author_id", right_index=True
    )
    fake_rel = (fake > null_max).groupby(level=0).any()

    # out of sample: does the group beat the offset on the val rows of the creator?
    y_va, b_va = va["y"].to_numpy(float), va["base"].to_numpy(float)
    m0 = creator_corrections(r_tr, a_tr, None, a_va, None, k_offset=k_offset)[0.0]
    pc_g = per_creator_rmse(y_va - b_va - corr_real, a_va, min_val_rows)
    pc_0 = per_creator_rmse(y_va - b_va - m0, a_va, min_val_rows)
    better = pc_g < pc_0.loc[pc_g.index]
    has = (
        out.groupby("author_id")["reliable"]
        .any()
        .reindex(better.index, fill_value=False)
    )
    summary = {
        "group": group,
        "alpha": float(alpha),
        "n_creators": int(out["author_id"].nunique()),
        "share_pairs_reliable": float(out["reliable"].mean()),
        "share_pairs_reliable_null": float((fake > null_max).mean()),
        "share_creators_with_advice": float(
            out.groupby("author_id")["reliable"].any().mean()
        ),
        "share_creators_with_advice_null": float(fake_rel.mean()),
        "val_share_better_with_advice": float(better[has].mean())
        if has.any()
        else None,
        "val_share_better_without_advice": float(better[~has].mean())
        if (~has).any()
        else None,
        "n_val_creators_with_advice": int(has.sum()),
    }
    return out, summary


METRIC_COLS = (
    "rmse",
    "r2",
    "rmse_trimmed",
    "auc_beats_median",
    "median_creator_spearman",
    "top25_hit_rate",
    "base_rate",
)


def metrics_table(folds_table: pd.DataFrame, verdict_rows: list[dict]) -> pd.DataFrame:
    """Mean over folds of every metric: global, M0, and each group at its chosen alpha."""
    ft = folds_table
    picks = [ft["variant"].isin(["global", "M0"])]
    for v in verdict_rows:
        picks.append(ft["variant"].eq(v["variant"]) & ft["alpha"].eq(v["alpha"]))
    sel = ft[np.logical_or.reduce(picks)]
    cols = [c for c in METRIC_COLS if c in sel.columns]
    order = ["global", "M0"] + [v["variant"] for v in verdict_rows]
    return sel.groupby("variant")[cols].mean().reindex(order).round(4)


def variance_share_creator(train: pd.DataFrame) -> dict:
    """How much of the variance of log-views is just "which creator" (train rows)."""
    y = train["target_abs"].astype(float)
    means = y.groupby(train["author_id"]).transform("mean")
    return {
        "var_target_abs": float(y.var()),
        "share_between_creators": float(means.var() / y.var()),
        "share_within_creators": float((y - means).var() / y.var()),
    }
