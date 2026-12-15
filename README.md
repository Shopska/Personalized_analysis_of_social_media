# Personalized Analysis of Creator Performance with Explainable ML

[![lint](https://github.com/Shopska/Personalized_analysis_of_social_media/actions/workflows/lint.yml/badge.svg)](https://github.com/Shopska/Personalized_analysis_of_social_media/actions/workflows/lint.yml)

Semester project for the **Artificial Intelligence** course, Faculty of Applied Sciences, Ukrainian Catholic University (2026).

**Team:** Olha Kaplysh · Anastasiia Shopska

## The problem

Analytics tools for creators (vidIQ, TubeBuddy, TikTok Creative Center) learn from thousands of creators at once and give the same generic advice to everyone. But what works for one creator may not matter for another: niches, styles and audiences differ.

We want to predict how well a creator's video will perform **compared to that creator's usual level**, and explain *why* with SHAP, so a creator gets concrete, personal advice on what to change.

## Approach

1. **Relative target.** We predict `log1p(views at day 14)` minus the creator's median over their *training* (older) videos. This removes "big account vs small account" and leaves the effect of the video itself.
2. **Honest evaluation.** Per-creator chronological split: the latest 20% of each creator's videos are the test set, with a 14-day embargo between train and test (a video's day-14 outcome must already be known). Cross-validation is chronological too.
3. **Global baseline models** trained on all creators together (Random Forest, XGBoost, LightGBM).
4. **Per-creator models** trained on each creator's own history, compared against the global baseline.
5. **SHAP** to explain predictions, and optionally an LLM layer that turns SHAP output into plain-language advice.

## Project status

| Stage | Status |
|---|---|
| Data loading and cleaning | ✅ done |
| EDA and target selection | ✅ done |
| Feature engineering (106 features, leakage-checked) | ✅ done |
| Global baseline models + feature group ablation | ✅ done |
| Leakage audit → switch to a chronological split with embargo | ✅ done (NB08–09) |
| Drift features and a rolling target (attempts to fix per-creator bias) | ✅ done, negative result (NB11–12, NB14) |
| New features: follower growth, sound/hashtag trends, hooks | ⏳ in progress |
| Final feature set, per-creator models vs global, SHAP | ⏳ next |
| LLM recommendations (checked facts → LLM → automatic check, NB18) | ✅ code; examples to generate |
| Demo app (rebuild on the final model) | ⏳ optional |

Detailed plan and owners: [`docs/plan.md`](docs/plan.md).

## Data

[`lingbow/tiktok-video-engagement-200k`](https://huggingface.co/datasets/lingbow/tiktok-video-engagement-200k) on Hugging Face (CC-BY-NC-4.0), three tables:

- `videos`: 209,543 videos with metadata and AI-extracted content features (summary, topic, emotion scores, music source)
- `creator_daily`: daily account snapshots (followers, likes, video count)
- `engagement_daily`: daily view/like/comment counts per video

After cleaning and keeping creators with ≥ 30 videos: **200,616 videos from 1,437 creators**. For every creator, the latest 20% of their videos go to test and the earlier ones to train, minus a 14-day embargo before the first test video. Every creator has videos in both parts, which per-creator models need.

Raw data is not stored in git; `scripts/download_data.py` downloads it.

## Key findings so far

- **Day 14 is the right target point.** By day 14 a video has a median 95.7% of its final views, and day-14 data covers 100% of videos (day 30 covers only 35%).
- **The creator explains most of the views.** `author_id` alone explains 73% of the variance in absolute views. That's why we use a relative target.
- **Feature effects differ between creators** (e.g. video duration helps some creators and hurts others). This motivates per-creator models.
- **Leakage control:** features use only data available before publication; precomputed text statistics were dropped because their missingness depends on the collection date, not the content.
- **The random split leaked (NB08).** Account counters (followers, total likes) grow almost monotonically, so they act as a "creator clock": with a random split the model found train videos of the same creator from the same days, whose outcome would not be known yet in reality. On a chronological split with embargo the models keep about two thirds of their gain over the trivial baseline.
- **Per-creator bias is a stable creator offset, not drift (NB11, NB12).** Drift features and a rolling target (median of the last 10 known videos) did not remove it: the rolling baseline is too noisy and made the model worse. We keep `target_rel`; reducing this bias is a direct test for per-creator models.

## Results (chronological split with embargo, relative target)

| Model | RMSE ↓ | MAE ↓ | R² ↑ | Spearman ↑ | Median per-creator Spearman ↑ |
|---|---|---|---|---|---|
| B1 · Random Forest | **0.998** | **0.649** | **0.089** | **0.253** | **0.189** |
| B2 · XGBoost | 1.006 | 0.651 | 0.074 | 0.233 | 0.175 |
| C1 · LightGBM | 1.008 | 0.652 | 0.070 | 0.231 | 0.169 |
| A2 · Creator mean (trivial) | 1.033 | 0.684 | 0.024 | 0.069 | — |
| A3 · Median of last 10 known videos (trivial) | 1.060 | 0.672 | −0.029 | 0.226 | −0.052 |
| A1 · Predict 0 (trivial) | 1.069 | 0.669 | −0.045 | — | — |

- Raw RMSE is not comparable with the midterm numbers: the chronological test set is harder (even predict-0 goes from 1.000 to 1.069). Compare the gain over predict-0 instead: B1 gains 0.070 (0.089 on the old random split).
- B1 Random Forest is now the best global model and significantly better than B2.
- **Ablation on the chronological split:** only `creator_context` and `format` clearly help; the other groups are within fold noise. Emotion features were dropped (noise, no gain in CV).
- The midterm results on the random split are kept in [`results/leaderboard.csv`](results/leaderboard.csv) (`split = random`) and in notebooks 04–07, but they are optimistic.

<p align="center">
  <img src="results/figures/nb09_random_vs_chrono.png" width="48%">
  <img src="results/figures/nb09_ablation_loo.png" width="48%">
</p>

Full experiment log: [`results/experiments.md`](results/experiments.md) · metrics: [`results/leaderboard.csv`](results/leaderboard.csv)

## Notebooks

| # | Notebook | What it does | |
|---|---|---|---|
| 01 | [Data exploration](notebooks/01-data-exploration.ipynb) | Audit of the three tables, nulls, distributions | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shopska/Personalized_analysis_of_social_media/blob/main/notebooks/01-data-exploration.ipynb) |
| 02 | [Target selection](notebooks/02-target-selection.ipynb) | Day 14 and relative target | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shopska/Personalized_analysis_of_social_media/blob/main/notebooks/02-target-selection.ipynb) |
| 03 | [Feature engineering](notebooks/03-feature-engineering.ipynb) | 106 features in 14 groups, leakage checks | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shopska/Personalized_analysis_of_social_media/blob/main/notebooks/03-feature-engineering.ipynb) |
| 04 | [Baseline models](notebooks/04-baseline-models.ipynb) | Trivial baselines, global RF and XGBoost, first SHAP plot | |
| 05 | [Alternative models](notebooks/05-alternative-models.ipynb) | Global LightGBM and Ridge | |
| 06 | [Model comparison](notebooks/06-model-comparison.ipynb) | Leaderboard and significance tests | |
| 07 | [Feature ablation](notebooks/07-feature-ablation.ipynb) | Which feature groups matter | |
| 08 | [Leakage audit](notebooks/08-leakage-audit.ipynb) | Why `creator_context` looked too strong: the random split leaked | |
| 09 | [Chronological evaluation](notebooks/09-chrono-evaluation.ipynb) | Models and ablation on the chronological split with embargo | |
| 10 | [FE baseline](notebooks/10-fe-baseline.ipynb) | Step-0 baseline for new features (RF without emotions, per-fold CV) | |
| 11 | [Drift features](notebooks/11-drift-features.ipynb) | Creator form / drift features; negative result | |
| 12 | [Rolling target](notebooks/12-rolling-target.ipynb) | Rolling target vs `target_rel`; negative result, `target_rel` kept | |
| 14 | [Form / drift in the harness](notebooks/14-form-drift-harness.ipynb) | Form and drift groups on `target_rel`; both rejected | |

Notebooks 04–07 use the old random split and are kept as a record of the midterm. All notebooks are committed with outputs, so results are visible without running them.

## How to run

**Google Colab (recommended).** Click a Colab badge above. In notebooks 01–03 the first cell clones the repo and installs the package automatically. Run notebooks in order: 03 builds the feature table that 04–07 use. Training in 04 takes ~30 min.

**Locally** (Python ≥ 3.11):

```bash
git clone https://github.com/Shopska/Personalized_analysis_of_social_media.git
cd Personalized_analysis_of_social_media
make setup        # create .venv, install dependencies and the package
make reproduce    # download data -> features -> chronological split -> train global models -> evaluate
make test         # run tests
```

## Repository structure

```
├── src/creator_analytics/   # all reusable code: data, targets, features, models, evaluation
├── notebooks/               # 01–14, the analysis narrative
├── tests/                   # pytest tests
├── scripts/                 # data download, ablation run
├── config/default.yaml      # paths, split, CV and feature settings
├── results/                 # metrics, leaderboard, figures
├── app/                     # Streamlit demo (work in progress)
└── docs/                    # proposal, slides, plan, related work
```

## Plan, related work and slides

- [Plan to the final defense](docs/plan.md): status, pre-registered rules, stages and owners
- [Related work](docs/related-work.md): research, existing tools, and where our project fits
- [Midterm slides](docs/slides/midterm.pdf)

## Team

- **Olha Kaplysh**: data, preprocessing, EDA, feature engineering
- **Anastasiia Shopska**: modelling, evaluation, documentation

## References

1. L. Breiman. *Random Forests.* Machine Learning, 45:5–32, 2001.
2. T. Chen, C. Guestrin. *XGBoost: A Scalable Tree Boosting System.* KDD, 2016.
3. S. M. Lundberg, S.-I. Lee. *A Unified Approach to Interpreting Model Predictions.* NeurIPS, 2017.

Project proposal: [`docs/proposal/proposal_Kaplysh_Shopska.pdf`](docs/proposal/proposal_Kaplysh_Shopska.pdf)

## License

Code: [MIT](LICENSE). Data: CC-BY-NC-4.0 (non-commercial use only).
