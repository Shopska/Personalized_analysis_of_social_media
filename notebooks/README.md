# notebooks/

The analysis, step by step. All notebooks are committed **with outputs**, so results are visible on GitHub without re-running anything.

## Notebooks

Run them in order: each one uses the outputs of the previous ones.

| # | Notebook | Goal | Main output |
|---|---|---|---|
| 01 | `01-data-exploration.ipynb` | Audit the three raw tables: size, nulls, distributions, join integrity | Dataset overview |
| 02 | `02-target-selection.ipynb` | Choose the measurement day (14) and the relative target | Target decision |
| 03 | `03-feature-engineering.ipynb` | Build 106 leakage-safe features in 14 groups | `data/processed/features.parquet`, `dataset_index.parquet`, `feature_spec.json` |
| 04 | `04-baseline-models.ipynb` | Trivial baselines (A1, A2), global Random Forest (B1) and XGBoost (B2) | `models/B1_global_rf.joblib`, `models/B2_global_xgb.joblib`, `results/predictions/nb04_predictions.parquet` |
| 05 | `05-alternative-models.ipynb` | Global LightGBM (C1) and Ridge (C2) | `models/alternative/`, `results/predictions/nb05_predictions.parquet` |
| 06 | `06-model-comparison.ipynb` | Leaderboard of all models + significance tests vs B2 | `results/leaderboard.csv`, `results/figures/nb06_leaderboard.png` |
| 07 | `07-feature-ablation.ipynb` | Which feature groups matter (27 combinations, B1 model) | `results/ablation.csv`, `results/figures/nb07_loo_contribution.png` |
| 08 | `08-leakage-audit.ipynb` | Leakage audit of `creator_context`: same-day snapshot fallback (removed) and the random split leaking through "creator clock" counters; lag test, chronological split with embargo | `results/figures/nb08_*.png` |
| 09 | `09-chrono-evaluation.ipynb` | Models, chronological CV and feature ablation on the chronological split with embargo; random vs chrono comparison; emotions dropped | `results/leaderboard.csv` (`split = chrono_embargo`), `results/ablation_chrono_embargo.csv`, `results/cv_preprocessing_check.csv`, `results/figures/nb09_*.png` |
| 10 | `10-fe-baseline.ipynb` | FE v2 step 0: baseline RF without emotions, per-fold chrono CV (reference for steps 1–4) | `results/fe_baseline.json`, `results/fe_experiments.csv` |
| 11 | `11-drift-features.ipynb` | FE step 1: creator form / drift features from known history, per-creator bias, decision criterion; why the step-0 baselines differ (0.9965 vs 0.9987) | `results/drift_cv_check.csv`, `results/baseline_discrepancy.csv`, `results/figures/nb11_*.png` |
| 12 | `12-rolling-target.ipynb` | Plan step 3: rolling target `target_roll`, leakage check, videos dropped by the 5-known rule, old vs new target on the same videos in log-views; success criterion not met | `results/roll_exclusions.csv`, `results/target_comparison*.csv`, `results/target_comparison_creators.parquet`, `results/figures/nb12_*.png` |
| 13 | `13-new-features.ipynb` | Plan step 6: new groups `follower_growth`, `trends`, `hooks` (zero-shot hook labels + 250-video review sample), leakage checks, each group vs the per-fold step-0 baseline; Colab with GPU | `results/fe_step6.json`, `results/fe_experiments.csv`, `results/figures/nb13_*.png`, `data/interim/hook_*` (Drive) |
| 14 | `14-form-drift-harness.ipynb` | Plan step 5: `form` and `drift` groups in the step-0 harness on `target_rel`, local baseline (`--baseline-path`); both mixed (1/4 folds), not kept | `results/fe_baseline_local.json`, `results/fe_experiments.csv`, `results/figures/nb14_*.png` |
| 15 | `15-ablation.ipynb` | Plan step 7: leave-one-group-out ablation on step 0 + `follower_growth`, per-fold preprocessing; rule in `docs/plan.md` (Colab, CPU); `timing`, `transcript`, `hashtags` dropped, 10 groups kept | `results/fe_step7.json`, `results/fe_experiments.csv`, `results/figures/nb15_*.png` |
| 16 | `16-per-creator.ipynb` | Plan step 8: global RF + per-creator offset and ridge slopes on OOB residuals with shuffled controls; business metrics; permutation test for reliable per-creator advice (Colab, CPU) | `results/per_creator_*.{json,csv}`, `results/figures/nb16_*.png` |
| 17 | `17-final-model-shap.ipynb` | Final global RF on all train → the one evaluation on test (baselines, offset, per-creator slopes vs shuffled), reliability of personal advice on test, exact TreeSHAP on test videos, profiles of 5 focus creators, advice from checked facts (Colab, CPU) | `results/final_test*`, `results/per_creator_reliability_final.csv`, `results/shap_final_*`, `results/figures/nb17_*.png` |
| 18 | `18-llm-advice-examples.ipynb` | LLM layer: checked facts → JSON → LLM (Gemini / Groq / Claude, one line in the config) → automatic check of every sentence → template if it fails; generated once for 40+5 creators so the demo needs no key or internet (Colab, CPU, ~5 min) | `results/advice_examples.json` |

**Notebooks 04–07 use the old random split** and are kept as the record of the midterm results. NB08 showed that this split leaked, so all later notebooks use the per-creator chronological split with a 14-day embargo (`split.method: chrono_embargo` in `config/default.yaml`). Don't compare raw RMSE between the two groups: compare the gain over predict-0.

Notebook numbers follow the order the work was done, so a missing number (e.g. 13) means that notebook is still on a feature branch.

`data/processed/` and `models/` are not in git, so the modelling notebooks need notebook 03 (or `make reproduce`) to be run first in the same environment.

## How to run

**Google Colab.** Open a notebook with its Colab badge (in the root README). Notebooks 01–03 start with a setup cell that clones the repo and installs the package; run it first. Things to keep in mind:
- Everything in `/content` is deleted when the session ends. Commit and push before closing, and keep large files (raw data, models) on Google Drive.
- Notebook 04 trains for ~30 minutes. Keep the tab active, or the free runtime may disconnect.
- To save an executed notebook to the repo: *File → Save a copy in GitHub*, same path in `notebooks/`.

**Locally** (after `make setup`):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/04-baseline-models.ipynb
```

Replace the file name to run any other notebook.

## Conventions

1. **Code that is used more than once lives in `src/creator_analytics/`**, notebooks import it.
2. **Every notebook starts with Goal, Input and Conclusion.** The conclusion is written after the analysis.
3. **Every result cell is followed by a short Result / Takeaway** explaining what the output means.
4. **Restart & Run All before committing**, so cell numbers go in order and the notebook runs from top to bottom.
5. **One notebook, one author at a time.** Git can't merge two people's changes to the same notebook.
