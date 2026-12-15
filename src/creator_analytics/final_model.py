"""Final global model on the whole train split, one evaluation on test, SHAP (notebook 17).

Everything here was chosen on the chronological CV only (steps 0–8); this is the first
and only time the test split is used.

1. **Features**: the same set as the step-8 global RF (step-0 features +
   ``follower_growth``, minus the groups dropped by the step-7 ablation; the per-creator
   candidate groups are built too but kept out of the RF), fitted on all train rows
   (imputation, ``*_vs_creator``, categories, redundancy filter) and applied to test.
2. **Model**: the fixed RF of the harness (``fe_eval.rf_params``) on all train rows, with
   out-of-bag predictions, so the per-creator corrections of step 8 can be fitted on
   honest train residuals. This reuses :func:`per_creator.stage1_fold` with the test
   split in place of a CV validation fold.
3. **Test metrics**: trivial baselines (``A1``: predict 0 = the creator's train median;
   ``A3``: median of the creator's last 10 known videos), the global RF, global RF +
   creator offset (``M0``) and + per-creator slopes of each candidate group at the
   ``alpha`` chosen in step 8, with the shuffled controls — plain RMSE and the business
   metrics of step 8.
4. **Reliability of personal advice**: :func:`per_creator.reliability` on the full train
   (slopes) and test (out-of-sample check).
5. **SHAP** (``shap.TreeExplainer``, exact for trees) of the global RF on a sample of test
   videos: all test videos of a few focus creators (for the qualitative analysis) plus
   random ones. TreeSHAP on a deep RF is slow (~1 s per video for 100 trees on one
   core), so rows are explained in chunks, in parallel, and each chunk is cached.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from creator_analytics import features as fe
from creator_analytics import per_creator as pcr
from creator_analytics.models import FoldData

logger = logging.getLogger(__name__)

ROW_COLS = ["video_id", "author_id", "create_dt", "target_abs"]


# ── 1–2. Features and the final model ────────────────────────────────────────


def final_fold(
    config: dict,
    base: pd.DataFrame,
    base_groups: dict[str, list[str]],
    groups: Iterable[str] = pcr.CANDIDATE_GROUPS,
) -> tuple[FoldData, pd.DataFrame]:
    """Train → test as one "fold": features fitted on the train rows, applied to test.

    Returns the fold (``train_idx`` / ``val_idx`` are positions in the returned rows,
    train first) and the rows (``video_id``, ``author_id``, ``create_dt``,
    ``target_abs``, ``known_med10``, ``creator_baseline``, ``split``).
    """
    from creator_analytics.pipeline import feature_params

    tr = np.flatnonzero(base["split"].eq("train").to_numpy())
    te = np.flatnonzero(base["split"].eq("test").to_numpy())
    params = feature_params(config, pcr.build_exclude_groups(config, groups))
    X_tr, X_te, sel = fe.fold_feature_frames(base, base_groups, tr, te, **params)
    cols = [c for c in ROW_COLS + ["known_med10", "creator_baseline", "split"] if c in base.columns]
    rows = base.iloc[np.concatenate([tr, te])][cols].reset_index(drop=True)
    fold = FoldData(
        X_tr.reset_index(drop=True),
        X_te.reset_index(drop=True),
        np.arange(len(tr)),
        np.arange(len(tr), len(tr) + len(te)),
        sel.groups,
    )
    logger.info(
        "Final fold: %d train / %d test rows, %d columns",
        len(tr),
        len(te),
        X_tr.shape[1],
    )
    return fold, rows


@dataclass
class FinalModel:
    pipe: object  # sklearn Pipeline (median imputer + RF)
    features: list[str]  # global RF features, in order
    frame: pd.DataFrame  # stage-1 frame: role train / val (= test), y, base, candidates
    meta: dict  # {"global_features", "groups"}
    rows: pd.DataFrame  # same order as ``frame``
    X_test: pd.DataFrame  # test rows, global features (before imputation)


def fit_final(
    config: dict,
    base: pd.DataFrame,
    base_groups: dict[str, list[str]],
    groups: Iterable[str] = pcr.CANDIDATE_GROUPS,
) -> FinalModel:
    groups = list(groups)
    fold, rows = final_fold(config, base, base_groups, groups)
    t0 = time.time()
    frame, meta, pipe = pcr.stage1_fold(
        fold,
        0,
        rows,
        config["fe_eval"]["rf_params"],
        config["seed"],
        groups,
        return_model=True,
    )
    logger.info("Final RF on %d features: %.0fs", len(meta["global_features"]), time.time() - t0)
    meta = {**meta, "fold": "final (train → test)"}
    return FinalModel(
        pipe=pipe,
        features=meta["global_features"],
        frame=frame,
        meta=meta,
        rows=rows,
        X_test=fold.X_val[meta["global_features"]].reset_index(drop=True),
    )


# ── 3. Test metrics ──────────────────────────────────────────────────────────


def chosen_alphas(step8: dict | None, default: float = 1000.0) -> dict[str, float]:
    """``{variant: alpha}`` from ``results/per_creator_step8.json`` (verdicts)."""
    if not step8:
        return {}
    return {v["variant"]: float(v["alpha"]) for v in step8.get("verdicts", [])}


def creator_bias(err: np.ndarray, authors: np.ndarray, min_rows: int = 5) -> float:
    """Median over creators (≥ ``min_rows`` test videos) of |mean error|."""
    s = pd.Series(err).groupby(np.asarray(authors))
    m = s.mean()[s.size() >= min_rows]
    return float(m.abs().median())


def _row(name: str, y: np.ndarray, pred: np.ndarray, authors: np.ndarray) -> dict:
    e = y - pred
    return {
        "variant": name,
        "rmse": float(np.sqrt(np.mean(e**2))),
        "r2": float(1 - np.mean(e**2) / np.var(y)),
        "median_creator_abs_bias": creator_bias(e, authors),
        **pcr.business_metrics(y, pred, authors),
    }


def test_metrics(
    model: FinalModel,
    alphas: dict[str, float] | None = None,
    k_offset: float = 5.0,
    n_shuffles: int = 3,
    seed: int = 42,
    default_alpha: float = 1000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(summary, full)``: one row per model on the test split; ``full`` = every alpha.

    Rows of ``summary``: ``A1_zero``, ``A3_recent_median``, ``global_RF``,
    ``global_RF+offset`` (M0), then ``+g`` for each candidate group at its step-8
    ``alpha`` (``default_alpha`` if step 8 has none) with the matching ``+g_shuffled``
    control (RMSE only).
    """
    alphas = alphas or {}
    fr, rows = model.frame, model.rows
    va = fr["role"].eq("val").to_numpy()
    y, b = fr.loc[va, "y"].to_numpy(float), fr.loc[va, "base"].to_numpy(float)
    a = fr.loc[va, "author_id"].to_numpy()
    out = [_row("A1_zero", y, np.zeros_like(y), a)]
    if {"known_med10", "creator_baseline"} <= set(rows.columns):
        a3 = (rows["known_med10"] - rows["creator_baseline"]).fillna(0.0).to_numpy()
        out.append(_row("A3_recent_median", y, a3[va], a))
    out.append(_row("global_RF", y, b, a))

    grid = sorted(
        {alphas.get(f"+{g}", default_alpha) for g in model.meta["groups"]}
        | {alphas.get("+all", default_alpha)}
    )
    full = pcr.score_fold(
        fr, model.meta["groups"], grid, k_offset, n_shuffles, seed, min_val_rows=3
    )
    m0 = full[full["variant"].eq("M0")].iloc[0].to_dict()
    m0_corr = pcr.creator_corrections(
        (fr.loc[~va, "y"] - fr.loc[~va, "base"]).to_numpy(float),
        fr.loc[~va, "author_id"].to_numpy(),
        None,
        a,
        None,
        k_offset=k_offset,
    )[0.0]
    row = _row("global_RF+offset", y, b + m0_corr, a)
    assert abs(row["rmse"] - m0["rmse"]) < 1e-9
    out.append(row)
    for v in [
        x for x in full["variant"].unique() if x.startswith("+") and not x.endswith("_shuffled")
    ]:
        al = alphas.get(v, default_alpha)
        real = full[full["variant"].eq(v) & full["alpha"].eq(al)].iloc[0]
        null = full[full["variant"].eq(f"{v}_shuffled") & full["alpha"].eq(al)].iloc[0]
        r = {k: real[k] for k in real.index if k in pcr.METRIC_COLS}
        out.append(
            {
                "variant": f"global_RF+offset{v}",
                **r,
                "alpha": al,
                "rmse_shuffled": float(null["rmse"]),
                "share_better_vs_offset": float(real["share_better_vs_M0"]),
                "share_better_vs_offset_shuffled": float(null["share_better_vs_M0"]),
            }
        )
    summary = pd.DataFrame(out).set_index("variant")
    summary["n_test"] = int(va.sum())
    return summary, full


# ── 5. SHAP ──────────────────────────────────────────────────────────────────


def focus_creators(
    reliability: pd.DataFrame | None,
    test_authors: pd.Series,
    n: int = 5,
    min_test: int = 10,
    extra: Iterable = (),
) -> list:
    """Creators for the qualitative SHAP analysis.

    ``extra`` first, then the creators with the most reliable personal slopes (ties →
    more test videos), then the creators with the most test videos; only creators with
    ≥ ``min_test`` test videos.
    """
    counts = test_authors.value_counts()
    ok = set(counts[counts >= min_test].index)
    out = [x for x in extra if x in counts.index]
    if reliability is not None and len(reliability):
        rel = reliability[reliability["reliable"].astype(bool)]
        score = rel.groupby("author_id").size().rename("n_rel").to_frame()
        score["n_test"] = counts.reindex(score.index).fillna(0)
        score = score[score.index.isin(ok)].sort_values(["n_rel", "n_test"], ascending=False)
        out += [x for x in score.index if x not in out]
    out += [x for x in counts.index if x in ok and x not in out]
    return out[: max(n, len([x for x in extra if x in counts.index]))]


def shap_sample(
    test_authors: pd.Series,
    n_rows: int = 800,
    focus: Iterable = (),
    max_per_focus: int = 40,
    seed: int = 42,
) -> np.ndarray:
    """Positions (in ``test_authors``) of the test videos to explain, sorted.

    All test videos of the focus creators (up to ``max_per_focus`` each, the latest
    ones), then a uniform random sample of the other creators' test videos up to ``n_rows``.
    """
    a = test_authors.reset_index(drop=True)
    focus = list(focus)
    picked: list[int] = []
    for c in focus:
        pos = np.flatnonzero(a.eq(c).to_numpy())
        picked += pos[-max_per_focus:].tolist()
    rest = np.flatnonzero(~a.isin(list(focus)).to_numpy())
    k = max(0, min(len(rest), n_rows - len(picked)))
    rng = np.random.default_rng(seed)
    picked += rng.choice(rest, size=k, replace=False).tolist()
    return np.sort(np.asarray(picked, dtype=int))


def _shap_chunk(explainer, X: np.ndarray) -> np.ndarray:
    return np.asarray(explainer.shap_values(X, check_additivity=False), dtype=np.float32)


def compute_shap(
    pipe,
    X: pd.DataFrame,
    chunk_size: int = 100,
    n_jobs: int = 2,
    cache_dir: str | Path | None = None,
    on_chunk: Callable[[Path], None] | None = None,
) -> tuple[pd.DataFrame, float, float]:
    """Exact TreeSHAP of ``pipe`` (imputer + RF) for the rows of ``X``.

    Returns ``(shap_values, base_value, max_additivity_error)``; ``shap_values`` has the
    columns and index of ``X``. SHAP is computed on the imputed matrix (what the RF
    sees), so a missing value gets the SHAP of the train median it was filled with.
    With ``cache_dir`` every finished chunk is saved (``shap_chunk_XXXX.npy``) and a
    re-run only computes the missing ones; ``on_chunk(path)`` is called for each new one
    (the notebook copies it to Drive).
    """
    import shap
    from joblib import Parallel, delayed

    rf = pipe.named_steps["rf"]
    Xi = pipe.named_steps["imp"].transform(X.to_numpy()).astype(np.float32)
    explainer = shap.TreeExplainer(rf)
    base_value = float(np.ravel(explainer.expected_value)[0])
    starts = list(range(0, len(Xi), chunk_size))
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        sig = {"n_rows": len(Xi), "chunk_size": chunk_size, "n_features": Xi.shape[1]}
        sig_path = cache / "shap_signature.json"
        if sig_path.exists() and json.loads(sig_path.read_text()) != sig:
            raise RuntimeError(
                f"{cache} holds SHAP chunks of another sample {json.loads(sig_path.read_text())}; "
                "delete the folder or use another cache_dir"
            )
        sig_path.write_text(json.dumps(sig))

    def path(i):
        return cache / f"shap_chunk_{i:04d}.npy" if cache else None

    parts: dict[int, np.ndarray] = {}
    todo = []
    for i, s in enumerate(starts):
        p = path(i)
        if p is not None and p.exists():
            parts[i] = np.load(p)
        else:
            todo.append(i)
    if parts:
        logger.info("SHAP: %d / %d chunks cached", len(parts), len(starts))
    t0, done = time.time(), 0
    for b in range(0, len(todo), max(1, n_jobs)):
        batch = todo[b : b + max(1, n_jobs)]
        res = Parallel(n_jobs=min(n_jobs, len(batch)))(
            delayed(_shap_chunk)(explainer, Xi[starts[i] : starts[i] + chunk_size]) for i in batch
        )
        for i, r in zip(batch, res):
            parts[i] = r
            if cache:
                np.save(path(i), r)
                if on_chunk:
                    on_chunk(path(i))
        done += sum(len(parts[i]) for i in batch)
        left = sum(min(chunk_size, len(Xi) - starts[i]) for i in todo) - done
        rate = (time.time() - t0) / done
        logger.info(
            "SHAP: %d rows in %.0fs (%.2f s/row), ~%.0f min left",
            done,
            time.time() - t0,
            rate,
            rate * left / 60,
        )
    vals = np.concatenate([parts[i] for i in range(len(starts))])
    err = float(np.max(np.abs(base_value + vals.sum(axis=1) - rf.predict(Xi))))
    return pd.DataFrame(vals, columns=X.columns, index=X.index), base_value, err


def global_importance(shap_values: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature, and the direction of its effect.

    ``direction`` = Spearman correlation between the feature's value and its SHAP over
    the sample: > 0 → higher values push the prediction up. Near 0 → the effect is not
    monotone (or the feature is almost constant), so no "more / less" advice.
    """
    rows = []
    for c in shap_values.columns:
        x, s = X[c], shap_values[c]
        ok = x.notna()
        rho = (
            float(pd.Series(x[ok].to_numpy()).rank().corr(pd.Series(s[ok].to_numpy()).rank()))
            if ok.sum() > 2 and x[ok].nunique() > 1
            else float("nan")
        )
        rows.append(
            {
                "feature": c,
                "mean_abs_shap": float(s.abs().mean()),
                "direction": rho,
                "description": fe.describe_feature(c),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def creator_profile(
    shap_values: pd.DataFrame,
    authors: pd.Series,
    author,
    importance: pd.DataFrame,
    top_n: int = 8,
) -> pd.DataFrame:
    """Top features of one creator by mean |SHAP| over the creator's explained videos.

    ``mean_shap`` (signed) > 0 = on this creator's videos the feature pushes the
    prediction above the creator's usual level on average; ``rank_global`` = the
    feature's rank in the global importance (1 = most important), to see how specific
    the creator's profile is.
    """
    s = shap_values[np.asarray(authors) == author]
    if s.empty:
        return pd.DataFrame(columns=["feature", "mean_abs_shap", "mean_shap", "rank_global"])
    rank = pd.Series(np.arange(1, len(importance) + 1), index=importance["feature"])
    prof = pd.DataFrame({"mean_abs_shap": s.abs().mean(), "mean_shap": s.mean()}).sort_values(
        "mean_abs_shap", ascending=False
    )
    prof["rank_global"] = rank.reindex(prof.index).to_numpy()
    prof["n_videos"] = len(s)
    return prof.head(top_n).rename_axis("feature").reset_index()
