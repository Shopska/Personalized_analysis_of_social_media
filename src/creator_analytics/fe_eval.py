"""Feature-engineering experiments on the chronological CV (plan step 0 onwards).

Protocol (agreed before the per-creator models):

- every candidate is scored with the **same** global RF (fixed params from
  ``config.fe_eval.rf_params``) on the **same** chronological CV folds with embargo
  (:func:`creator_analytics.pipeline.cv_folds_for`); the relative target is re-centred
  on each fold's train rows;
- a candidate is compared with the saved baseline **fold by fold**: a feature group is
  kept only if ΔRMSE has the same sign in every fold (all folds better);
- the baseline (step 0) is the global RF **without emotion features**: emotions are no
  longer used in the global model (they are to be tried again in per-creator models).

The test split is never touched here: all choices are made on CV only.

Public API:
    resolve_features   – spec features minus excluded groups / features
    harness_groups     – groups a candidate can add (main groups + form / drift)
    run_group_ablation – step 7: leave-one-group-out on the per-fold baseline
    ablation_verdict   – step 7 rule: drop a group or keep it
    cv_per_fold        – per-fold CV metrics of the fixed RF on a feature list
    compare_folds      – fold-by-fold Δ vs the baseline and a verdict
    save_baseline / load_baseline / check_same_folds
    append_log         – one row per experiment in ``results/fe_experiments.csv``
"""

from __future__ import annotations

import datetime
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from creator_analytics.ablation import cv_global_rf
from creator_analytics.models import FoldData

logger = logging.getLogger(__name__)

# Everything derived from the six emotion scores. Matched against feature_spec groups
# and feature names, so it works whatever survived the redundancy filter.
EMOTION_GROUPS = ("emotions", "cat_dominant_emotion")
EMOTION_FEATURE_PREFIXES = ("emotion_", "dominant_emotion")


# ── Feature lists ─────────────────────────────────────────────────────────────


def resolve_features(
    spec: dict,
    exclude_groups: Iterable[str] = (),
    exclude_features: Iterable[str] = (),
    exclude_prefixes: Iterable[str] = (),
) -> tuple[list[str], list[str]]:
    """Return ``(kept, dropped)``: spec features without the excluded groups/names.

    Unknown group names raise, so a typo in the config can't silently keep a group.
    Order of ``spec["features"]`` is preserved (the RF is order-sensitive via seeds).
    """
    groups = spec["groups"]
    unknown = [g for g in exclude_groups if g not in groups]
    if unknown:
        raise KeyError(f"Unknown feature groups {unknown}; known: {sorted(groups)}")
    drop = {f for g in exclude_groups for f in groups[g]}
    drop |= set(exclude_features)
    prefixes = tuple(exclude_prefixes)
    if prefixes:
        drop |= {f for f in spec["features"] if f.startswith(prefixes)}
    kept = [f for f in spec["features"] if f not in drop]
    dropped = [f for f in spec["features"] if f in drop]
    return kept, dropped


def harness_groups(spec: dict) -> dict[str, list[str]]:
    """Groups a candidate can add: the main set's groups plus the groups that only live in
    extra feature sets (``spec["feature_sets"]``, e.g. ``form`` and ``drift``)."""
    groups = {g: list(f) for g, f in spec["groups"].items()}
    for fset in (spec.get("feature_sets") or {}).values():
        for g, feats in fset["groups"].items():
            groups.setdefault(g, list(feats))
    return groups


def emotion_features(spec: dict) -> list[str]:
    """All emotion-derived features present in the spec (for checks and reports)."""
    groups = [g for g in EMOTION_GROUPS if g in spec["groups"]]
    _, dropped = resolve_features(spec, groups, exclude_prefixes=EMOTION_FEATURE_PREFIXES)
    return dropped


# ── CV ────────────────────────────────────────────────────────────────────────


def cv_per_fold(
    train: pd.DataFrame,
    features: list[str] | list[list[str]],
    folds: list[tuple[np.ndarray, np.ndarray]] | list[FoldData],
    rf_params: dict,
    seed: int = 42,
    use_fold_target: bool = True,
    target: str = "target_rel",
) -> pd.DataFrame:
    """Per-fold CV metrics of the fixed global RF on ``features``.

    ``train`` holds the train rows only (``target``, ``target_abs``, ``author_id``
    and the features). With ``use_fold_target`` the relative target is re-centred on
    each fold's train rows, as in the main pipeline.

    ``target="target_roll"``: the rolling target (``targets.add_rolling_target``). Its
    baseline only uses videos known at publish time, so it is not re-centred per fold;
    videos without it (too short a known history) are left out of each fold's fit and
    scoring (``n_fit`` / ``n_scored``), while the folds stay the same.

    ``folds`` are index pairs into ``train`` (features fitted once on all train), or
    :class:`~creator_analytics.models.FoldData` with feature matrices refitted on each
    fold's train part (``pipeline.cv_fold_data``). With ``FoldData``, ``features`` is
    one list per fold, since generated columns can differ between folds.
    """
    per_fold_data = bool(folds) and isinstance(folds[0], FoldData)
    if per_fold_data:
        if len(features) != len(folds) or not all(isinstance(f, list) for f in features):
            raise ValueError("With FoldData folds, pass one feature list per fold")
        for k, (fold, feats) in enumerate(zip(folds, features)):
            missing = [f for f in feats if f not in fold.X_train.columns]
            if missing:
                raise KeyError(f"Fold {k + 1}: features not in the fold data: {missing[:10]}")
        X, sizes = None, [(len(f.train_idx), len(f.val_idx)) for f in folds]
    else:
        missing = [f for f in features if f not in train.columns]
        if missing:
            raise KeyError(f"Features not in the data: {missing[:10]}")
        X, sizes = train[features], [(len(tr), len(va)) for tr, va in folds]
    recentre = use_fold_target and target == "target_rel"
    target_abs = train["target_abs"] if recentre else None
    res = cv_global_rf(
        X,
        train[target],
        train["author_id"],
        features=features,
        rf_params=rf_params,
        seed=seed,
        cv=folds,
        target_abs=target_abs,
    )
    out = pd.DataFrame(res)
    out.insert(0, "fold", np.arange(1, len(out) + 1))
    out.insert(1, "n_train", [n for n, _ in sizes])
    out.insert(2, "n_val", [n for _, n in sizes])
    return out


# ── Comparison ────────────────────────────────────────────────────────────────


def compare_folds(base_rmse: Iterable[float], cand_rmse: Iterable[float]) -> dict:
    """Fold-by-fold ΔRMSE = candidate − baseline (negative = candidate better).

    Verdict:
        ``better`` – Δ < 0 in every fold  → keep the group
        ``worse``  – Δ > 0 in every fold  → drop the group
        ``mixed``  – signs differ          → no consistent effect, drop (simpler model)
    """
    b = np.asarray(list(base_rmse), dtype=float)
    c = np.asarray(list(cand_rmse), dtype=float)
    if b.shape != c.shape or b.size == 0:
        raise ValueError(f"Fold counts differ: baseline {b.size}, candidate {c.size}")
    d = c - b
    if np.all(d < 0):
        verdict = "better"
    elif np.all(d > 0):
        verdict = "worse"
    else:
        verdict = "mixed"
    return {
        "delta_per_fold": d.round(6).tolist(),
        "delta_mean": float(d.mean()),
        "n_folds_better": int((d < 0).sum()),
        "n_folds": int(d.size),
        "verdict": verdict,
    }


# ── Baseline persistence ──────────────────────────────────────────────────────


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001 — not a git checkout (e.g. a zip in Colab)
        return "unknown"


def fold_signature(folds: list[tuple[np.ndarray, np.ndarray]] | list[FoldData]) -> list[list[int]]:
    """``[[n_train, n_val], …]`` — enough to notice that the folds changed."""
    pairs = [(f.train_idx, f.val_idx) if isinstance(f, FoldData) else f for f in folds]
    return [[int(len(tr)), int(len(va))] for tr, va in pairs]


def save_baseline(
    path: str | Path,
    name: str,
    features: list[str],
    dropped: list[str],
    per_fold: pd.DataFrame,
    rf_params: dict,
    folds: list[tuple[np.ndarray, np.ndarray]],
    extra: dict | None = None,
) -> dict:
    payload = {
        "name": name,
        "date": datetime.date.today().isoformat(),
        "git_commit": _git_commit(),
        "n_features": len(features),
        "features": features,
        "dropped": dropped,
        "rf_params": rf_params,
        "folds": fold_signature(folds),
        "cv_rmse_per_fold": per_fold["rmse"].round(6).tolist(),
        "cv_rmse_mean": float(per_fold["rmse"].mean()),
        "cv_spearman_mean": float(per_fold["spearman"].mean()),
        "cv_median_creator_spearman_mean": float(per_fold["median_creator_spearman"].mean()),
        "per_fold": per_fold.round(6).to_dict(orient="records"),
        **(extra or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def load_baseline(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run `python scripts/run_fe_eval.py baseline`")
    return json.loads(path.read_text(encoding="utf-8"))


def check_same_folds(baseline: dict, folds: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """Raise if the current folds differ from the baseline's (data or config changed)."""
    now = fold_signature(folds)
    if now != baseline["folds"]:
        raise RuntimeError(
            "CV folds differ from the saved baseline "
            f"(baseline {baseline['folds']}, now {now}). The processed data or the CV "
            "config changed: re-run the baseline before comparing."
        )


# ── Log ───────────────────────────────────────────────────────────────────────

LOG_COLUMNS = [
    "date",
    "step",
    "name",
    "vs",
    "n_features",
    "cv_rmse_mean",
    "cv_spearman_mean",
    "cv_median_creator_spearman_mean",
    "rmse_per_fold",
    "delta_per_fold",
    "delta_mean",
    "n_folds_better",
    "verdict",
    "git_commit",
    "comment",
]


def append_log(path: str | Path, row: dict) -> pd.DataFrame:
    """Append one experiment to the CSV log (created with a header on first use)."""
    path = Path(path)
    full = {c: row.get(c, "") for c in LOG_COLUMNS}
    full["date"] = full["date"] or datetime.date.today().isoformat()
    full["git_commit"] = full["git_commit"] or _git_commit()
    for key in ("rmse_per_fold", "delta_per_fold"):
        if isinstance(full[key], (list, tuple, np.ndarray)):
            full[key] = json.dumps([round(float(v), 5) for v in full[key]])
    new = pd.DataFrame([full], columns=LOG_COLUMNS)
    log = pd.concat([pd.read_csv(path), new], ignore_index=True) if path.exists() else new
    path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(path, index=False)
    return log


# ── Step 6: new groups with per-fold preprocessing ───────────────────────────


def fold_feature_lists(
    folds: list[FoldData],
    exclude_groups: Iterable[str] = (),
    exclude_features: Iterable[str] = (),
    exclude_prefixes: Iterable[str] = (),
) -> list[list[str]]:
    """Per fold: the fold's selected features minus excluded groups / names / prefixes.

    Same exclusions as :func:`resolve_features`, applied to each fold's own selection
    (columns can differ between folds, e.g. top hashtags). Column order is kept.
    """
    groups, names, prefixes = set(exclude_groups), set(exclude_features), tuple(exclude_prefixes)
    out = []
    for f in folds:
        drop = {c for g, cols in f.groups.items() if g in groups for c in cols} | names
        out.append(
            [
                c
                for c in f.X_train.columns
                if c not in drop and not (prefixes and c.startswith(prefixes))
            ]
        )
    return out


def _log_row(step, name, vs, feats, res, cmp=None, comment="") -> dict:
    row = {
        "step": step,
        "name": name,
        "vs": vs,
        "n_features": int(np.median([len(f) for f in feats])),
        "cv_rmse_mean": float(res["rmse"].mean()),
        "cv_spearman_mean": float(res["spearman"].mean()),
        "cv_median_creator_spearman_mean": float(res["median_creator_spearman"].mean()),
        "rmse_per_fold": res["rmse"].tolist(),
        "comment": comment,
    }
    if cmp is not None:
        row.update({k: cmp[k] for k in ("delta_per_fold", "delta_mean", "n_folds_better")})
        row["verdict"] = cmp["verdict"]
    return row


def run_group_candidates(
    config: dict,
    train: pd.DataFrame,
    groups: Iterable[str],
    fold_data_fn=None,
    step: int = 6,
    log: bool = True,
    combine_kept: bool = True,
) -> dict:
    """Score the step-0 baseline and baseline + each group, all with per-fold preprocessing.

    Every run rebuilds its CV folds with :func:`pipeline.cv_fold_data` (every fitted step
    refitted on the fold's train part) and the main ``features.exclude_groups`` minus the
    candidate group. Emotion-derived features are removed as in the step-0 baseline.
    A group is kept only if ΔRMSE < 0 in every fold (:func:`compare_folds`). With
    ``combine_kept`` and two or more kept groups, they are also scored together.
    Rows are appended to ``fe_eval.log_path`` when ``log``. Returns a summary dict.
    """
    if fold_data_fn is None:
        from creator_analytics.pipeline import cv_fold_data as fold_data_fn
    ev, seed = config["fe_eval"], config["seed"]
    main_excl = list(config["features"].get("exclude_groups") or [])
    excl = {
        "exclude_groups": ev.get("exclude_groups", []),
        "exclude_features": ev.get("exclude_features", []),
        "exclude_prefixes": ev.get("exclude_prefixes", []),
    }
    base_name = ev.get("step6_baseline_name", "S0_RF_no_emotions_perfold")

    def folds_for(added: list[str]):
        folds = fold_data_fn(config, train, [g for g in main_excl if g not in added])
        return folds, fold_feature_lists(folds, **excl)

    def score(folds, feats):
        return cv_per_fold(train, feats, folds, ev["rf_params"], seed=seed)

    base_folds, base_feats = folds_for([])
    base_res = score(base_folds, base_feats)
    signature = fold_signature(base_folds)
    try:
        saved = load_baseline(ev["baseline_path"])
        same_folds = saved["folds"] == signature
    except FileNotFoundError:
        saved, same_folds = None, None
    summary = {
        "baseline": {
            "name": base_name,
            "n_features_per_fold": [len(f) for f in base_feats],
            "cv_rmse_per_fold": base_res["rmse"].round(6).tolist(),
            "cv_rmse_mean": float(base_res["rmse"].mean()),
            "folds": signature,
            "same_folds_as_saved_step0": same_folds,
            "saved_step0_cv_rmse_mean": saved["cv_rmse_mean"] if saved else None,
        },
        "candidates": {},
    }
    del base_folds
    if log:
        append_log(
            ev["log_path"],
            _log_row(
                step,
                base_name,
                "",
                base_feats,
                base_res,
                comment="step 0 baseline re-scored with per-fold preprocessing (step 6 runs)",
            ),
        )

    def candidate(name: str, added: list[str]) -> dict:
        folds, feats = folds_for(added)
        new_cols = [
            [c for g in added for c in f.groups.get(g, []) if c in fl]
            for f, fl in zip(folds, feats)
        ]
        if not any(new_cols):
            logger.warning(
                "%s: no columns of %s left in the folds (not built, or all dropped as "
                "zero-variance / redundant)",
                name,
                added,
            )
            return {"groups": added, "verdict": "no_columns"}
        res = score(folds, feats)
        lost = [sorted(set(b) - set(fl)) for b, fl in zip(base_feats, feats)]
        cmp = compare_folds(base_res["rmse"], res["rmse"])
        out = {
            "groups": added,
            "new_features_per_fold": new_cols,
            "baseline_features_lost_per_fold": lost,
            "cv_rmse_per_fold": res["rmse"].round(6).tolist(),
            "cv_rmse_mean": float(res["rmse"].mean()),
            "cv_spearman_mean": float(res["spearman"].mean()),
            "cv_median_creator_spearman_mean": float(res["median_creator_spearman"].mean()),
            **cmp,
        }
        if log:
            note = f"per-fold preprocessing; new cols fold 1: {', '.join(new_cols[0]) or 'none'}"
            if any(lost):
                note += f"; baseline cols lost to redundancy: {sorted(set().union(*lost))}"
            append_log(ev["log_path"], _log_row(step, name, base_name, feats, res, cmp, note))
        return out

    for g in groups:
        summary["candidates"][f"+{g}"] = candidate(f"+{g}", [g])
    kept = [g for g in groups if summary["candidates"][f"+{g}"]["verdict"] == "better"]
    summary["kept_groups"] = kept
    if combine_kept and len(kept) > 1:
        name = "+" + "+".join(kept)
        summary["candidates"][name] = candidate(name, kept)
    return summary


# ── Step 7: group ablation on the per-fold baseline ──────────────────────────


def ablation_verdict(cmp: dict, max_worse_folds: int = 1) -> str:
    """Verdict for removing a group (``cmp`` = :func:`compare_folds` of without − with).

    ``drop`` – without the group the mean ΔRMSE is ≤ 0 and RMSE gets worse (Δ > 0) in at
    most ``max_worse_folds`` folds: the group adds nothing stable, the simpler model wins.
    ``keep`` – otherwise.
    """
    n_worse = sum(d > 0 for d in cmp["delta_per_fold"])
    return "drop" if cmp["delta_mean"] <= 0 and n_worse <= max_worse_folds else "keep"


def run_group_ablation(
    config: dict,
    train: pd.DataFrame,
    add_groups: Iterable[str] = (),
    groups: Iterable[str] | None = None,
    fold_data_fn=None,
    step: int = 7,
    log: bool = True,
    max_worse_folds: int = 1,
) -> dict:
    """Leave-one-group-out ablation with per-fold preprocessing.

    Baseline = step-0 features (no emotions) + ``add_groups`` (the groups kept at step 6),
    folds built once with :func:`pipeline.cv_fold_data`. Each candidate is the baseline
    minus one group's columns, scored on the same folds. A group is dropped by
    :func:`ablation_verdict`. If any group is dropped, the baseline minus all of them is
    scored too, as a check that the removals do not add up to a loss. ``groups`` limits
    the groups tried (default: every group present in the baseline folds).
    """
    if fold_data_fn is None:
        from creator_analytics.pipeline import cv_fold_data as fold_data_fn
    ev, seed = config["fe_eval"], config["seed"]
    add_groups = list(add_groups)
    main_excl = list(config["features"].get("exclude_groups") or [])
    excl = {
        "exclude_groups": ev.get("exclude_groups", []),
        "exclude_features": ev.get("exclude_features", []),
        "exclude_prefixes": ev.get("exclude_prefixes", []),
    }
    base_name = ev.get("step7_baseline_name", "S7_base")

    folds = fold_data_fn(config, train, [g for g in main_excl if g not in add_groups])
    base_feats = fold_feature_lists(folds, **excl)

    def score(feats):
        return cv_per_fold(train, feats, folds, ev["rf_params"], seed=seed)

    def group_cols(g: str) -> list[list[str]]:
        return [[c for c in f.groups.get(g, []) if c in fl] for f, fl in zip(folds, base_feats)]

    present = [g for g in dict.fromkeys(g for f in folds for g in f.groups) if any(group_cols(g))]
    tried = [g for g in (groups if groups is not None else present) if g in present]
    skipped = [g for g in (groups or []) if g not in present]
    if skipped:
        logger.warning("Not in the baseline folds, skipped: %s", skipped)

    logger.info("Step 7: %d groups to try: %s", len(tried), tried)
    t0 = time.time()
    base_res = score(base_feats)
    logger.info("Baseline scored: CV RMSE %.4f (%.0fs)", base_res["rmse"].mean(), time.time() - t0)
    summary = {
        "baseline": {
            "name": base_name,
            "added_groups": add_groups,
            "n_features_per_fold": [len(f) for f in base_feats],
            "cv_rmse_per_fold": base_res["rmse"].round(6).tolist(),
            "cv_rmse_mean": float(base_res["rmse"].mean()),
            "cv_spearman_mean": float(base_res["spearman"].mean()),
            "cv_median_creator_spearman_mean": float(base_res["median_creator_spearman"].mean()),
            "folds": fold_signature(folds),
        },
        "rule": f"drop if mean ΔRMSE ≤ 0 and worse in ≤ {max_worse_folds} fold(s)",
        "candidates": {},
    }
    if log:
        note = "per-fold preprocessing; step 0 + " + (", ".join(add_groups) or "nothing")
        append_log(ev["log_path"], _log_row(step, base_name, "", base_feats, base_res, None, note))

    def candidate(name: str, removed: list[str]) -> dict:
        rm = set().union(*(set(c) for g in removed for c in group_cols(g)))
        feats = [[c for c in fl if c not in rm] for fl in base_feats]
        res = score(feats)
        cmp = compare_folds(base_res["rmse"], res["rmse"])
        out = {
            "removed_groups": removed,
            "removed_features_per_fold": [
                sorted(set(fl) - set(f)) for fl, f in zip(base_feats, feats)
            ],
            "cv_rmse_per_fold": res["rmse"].round(6).tolist(),
            "cv_rmse_mean": float(res["rmse"].mean()),
            "cv_spearman_mean": float(res["spearman"].mean()),
            "cv_median_creator_spearman_mean": float(res["median_creator_spearman"].mean()),
            **cmp,
            "ablation": ablation_verdict(cmp, max_worse_folds),
        }
        if log:
            row = _log_row(step, name, base_name, feats, res, cmp, f"ablation: {out['ablation']}")
            append_log(ev["log_path"], row)
        return out

    for i, g in enumerate(tried, 1):
        t0 = time.time()
        c = summary["candidates"][f"-{g}"] = candidate(f"-{g}", [g])
        logger.info(
            "[%d/%d] -%s: mean Δ %+.4f → %s (%.0fs)",
            i,
            len(tried),
            g,
            c["delta_mean"],
            c["ablation"],
            time.time() - t0,
        )
    dropped = [g for g in tried if summary["candidates"][f"-{g}"]["ablation"] == "drop"]
    summary["dropped_groups"] = dropped
    summary["kept_groups"] = [g for g in present if g not in dropped]
    if len(dropped) > 1:
        name = "-" + "-".join(dropped)
        summary["candidates"][name] = candidate(name, dropped)
    return summary
