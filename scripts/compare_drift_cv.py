"""Do the form / drift features improve B1's chronological CV?

The CV half of the decision criterion of notebook 11, fixed before the results:
B1 RF with the same hyperparameters (the tuned B1_RF in models/chrono_embargo), the
same 4 chronological folds with per-fold preprocessing, main feature set vs main set +
form + drift. "Improves" = lower mean CV RMSE; per-fold RMSEs are saved to judge it.
Each fold trains on its full train part (no subsampling).

    python scripts/compare_drift_cv.py   ->  results/drift_cv_check.csv
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from creator_analytics.config import load_config  # noqa: E402
from creator_analytics.models import _cv_folds, _rf_pipeline  # noqa: E402
from creator_analytics.pipeline import (  # noqa: E402
    cv_fold_data,
    load_model,
    load_processed,
    set_exclude_groups,
)


def main() -> None:
    cfg = load_config("config/default.yaml")
    seed = cfg["seed"]
    params = load_model(cfg, "B1_RF").params
    print("B1 params:", params)
    data, _ = load_processed(cfg)
    train = data[data["split"].eq("train")].reset_index(drop=True)
    y, auth, ta = train["target_rel"], train["author_id"], train["target_abs"]

    rows = []
    for fset in ["main", "drift"]:
        folds = cv_fold_data(cfg, train, set_exclude_groups(cfg, fset))
        arrays = _cv_folds(None, y, auth, len(folds), seed, folds, ta)
        for k, ((X_tr, y_tr, X_va, y_va), fold) in enumerate(zip(arrays, folds)):
            t0 = time.time()
            pred = _rf_pipeline(params, seed).fit(X_tr, y_tr).predict(X_va)
            rmse = float(np.sqrt(np.mean((y_va - pred) ** 2)))
            rows.append(
                {"feature_set": fset, "fold": k + 1, "rmse": rmse, "n_features": len(fold.features)}
            )
            print(
                f"{fset:6s} fold {k + 1}: RMSE {rmse:.4f}  ({len(fold.features)} features, "
                f"{time.time() - t0:.0f}s)",
                flush=True,
            )

    out = pd.DataFrame(rows)
    out.to_csv("results/drift_cv_check.csv", index=False)
    wide = out.pivot(index="fold", columns="feature_set", values="rmse")
    wide["drift − main"] = wide["drift"] - wide["main"]
    print(wide.round(4).to_string())
    print("mean:", wide.mean().round(4).to_dict())


if __name__ == "__main__":
    main()
