# results/

Everything here is produced by the notebooks and **is committed**, so results can be checked without re-running the code. Don't edit these files by hand: re-run the notebook instead.

| File | What's inside | Created by |
|---|---|---|
| `leaderboard.csv` | Test metrics of all models (RMSE, MAE, R², Spearman, median per-creator Spearman) + comparison with B2 and with predict-0. Column `split`: `chrono_embargo` (current) or `random` (midterm) | NB06, NB09, `make reproduce` |
| `metrics.json` | Key test and CV values, used for slides and the README; keys prefixed `chrono_embargo/` are current, unprefixed ones are from the random split | `make reproduce` (CLI) |
| `experiments.md` | Log of all experiments: model, parameters, CV and test metrics, split, comments | NB04–NB12 |
| `ablation.csv` | Feature group ablation on the **random** split (27 combinations) | `scripts/run_ablation.py`, NB07 |
| `ablation_chrono_embargo.csv` | Feature group ablation on the chronological split with chronological CV | `scripts/run_ablation.py`, NB09 |
| `cv_preprocessing_check.csv` | CV with preprocessing fitted globally vs inside each fold (difference is noise) | `scripts/compare_cv_preprocessing.py`, NB09 |
| `fe_baseline.json` | Step-0 feature-engineering baseline (RF without emotions, per-fold chrono CV), Colab run; reference for new feature groups | `scripts/run_fe_eval.py baseline`, NB10 |
| `fe_experiments.csv` | One row per feature-group candidate vs the step-0 baseline: CV per fold, delta, "better in k/4 folds", verdict | `scripts/run_fe_eval.py`, NB10, NB14 |
| `drift_cv_check.csv` | CV per fold with and without drift / form features | `scripts/compare_drift_cv.py`, NB11 |
| `baseline_discrepancy.csv` | Why the step-0 baselines differed (0.9965 vs 0.9987): grid over trees, preprocessing and feature set | `scripts/compare_baselines.py`, NB11 |
| `predictions/nb04_predictions.parquet`, `nb05_predictions.parquet` | Test predictions on the random split (A1, A2, B1, B2, C1, C2) | NB04, NB05 |
| `predictions/chrono_embargo_predictions.parquet` | Test predictions on the chronological split; **not in git**, re-created by `make reproduce` (needed by NB09) | `make reproduce` |
| `predictions_global.parquet`, `per_creator_metrics_global.parquet` | Predictions and per-creator metrics of the old global XGBoost (random split), used by the Streamlit demo | old pipeline, to be regenerated |
| `shap_global_test.parquet` | SHAP values on the test set (old random-split model), used by the Streamlit demo; replaced by `shap_final_*` | old pipeline |
| `fe_baseline_local.json` | Step-0 harness baseline recomputed locally on `target_rel`, for local candidate runs (`run_fe_eval.py --baseline-path`); the default `fe_baseline.json` is Olia's Colab run | `scripts/run_fe_eval.py --baseline-path … baseline`, NB14 |
| `roll_exclusions.csv` | Videos / creators dropped by the rolling target's 5-known-videos rule, by split and creator size | `scripts/compare_targets.py`, NB12 |
| `target_comparison.csv`, `target_comparison_cv.csv`, `target_comparison_creators.parquet` | `target_rel` vs `target_roll` on the same videos: test metrics in log-views, CV per fold vs predict-0, per-creator bias | `scripts/compare_targets.py`, NB12 |
| `per_creator_step8.json`, `per_creator_folds.csv`, `per_creator_coefs.csv`, `per_creator_reliability.csv` | Step 8 on chrono CV: verdict per candidate group (offset / slopes vs shuffled control), metrics per fold, per-creator slopes and the permutation test of each creator × feature (fold 4) | `scripts/run_per_creator.py`, NB16 |
| `final_test.json`, `final_test_metrics.csv`, `final_test_predictions.parquet` | **Final test evaluation** (the only one): A1, A3, global RF, + creator offset, + per-creator slopes at the step-8 alpha with shuffled controls; business metrics; test predictions | `scripts/run_final_model.py`, NB17 |
| `per_creator_reliability_final.csv` | Per-creator slopes on all train, permutation test, used for personal advice (`recommend.py`) | `scripts/run_final_model.py`, NB17 |
| `advice_examples.json` | Pre-generated advice for 40 creators with checked facts + 5 without (read by the demo): per tip the text, `llm`/`template`, why an LLM sentence was rejected, and the fact (effect %, p-value, n videos); `meta` = provider, model, counts | `scripts/generate_advice_examples.py`, NB18 |
| `shap_final_test.parquet`, `shap_final_X.parquet`, `shap_final_importance.csv` | Exact TreeSHAP of the final global RF on a sample of test videos (all test videos of 5 focus creators + random ones), feature values, mean \|SHAP\| and direction per feature | `scripts/run_final_model.py`, NB17 |
| `figures/` | All figures from the notebooks; the prefix shows the source (`fig1–6` = NB02, `nbXX_` = notebook XX) | NB01–NB14 |

All metrics are computed on the **relative target** (`target_rel`). Current results use the per-creator chronological split with a 14-day embargo; tuning, ablation and feature decisions use chronological CV inside train, and the test split is used only for final evaluation. Rows and keys marked `random` come from the midterm random split (40,124 test videos) and are optimistic: don't compare their raw RMSE with chrono results.
