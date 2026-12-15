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
| New features: follower growth, sound/hashtag trends, hooks | ✅ done (NB13); `follower_growth` kept, `trends` and `hooks` moved to per-creator candidates |
| Final feature set (leave-one-group-out ablation) | ✅ done (NB15); `timing`, `transcript`, `hashtags` dropped from the global RF |
| Per-creator corrections vs global model | ✅ done (NB16, chrono CV) |
| Final model on test, SHAP, profiles of 5 focus creators | ✅ done (NB17) |
| LLM recommendations (checked facts → LLM → automatic check) | ✅ done (NB18), pre-generated examples in `results/advice_examples.json` |
| Demo app on the final model (Streamlit, works offline) | ✅ done ([`app/`](app/README.md)) |
| Final report, slides, poster | ⏳ next |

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

## Global models on chronological CV (before the final feature set)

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

## Final results on test (NB16–NB17)

All choices were made on the chronological CV; the test split was used **once**, in NB17 (40,715 test videos).

| Model | RMSE ↓ | R² ↑ | AUC "beats the creator's median" ↑ | Top-25% hit rate ↑ |
|---|---|---|---|---|
| A1 · Predict 0 ("a usual video") | 1.069 | −0.045 | 0.500 | 0.556 |
| A3 · Median of last 10 known videos | 1.060 | −0.029 | 0.612 | 0.537 |
| Global RF (final feature set) | 1.006 | 0.074 | 0.592 | 0.642 |
| Global RF + per-creator offset | 1.001 | 0.083 | 0.590 | 0.642 |
| **Global RF + offset + per-creator slopes (all candidate groups)** | **0.998** | **0.089** | **0.599** | **0.642** |

Base rate for the top-25% hit rate (share of test videos that beat their creator's median): 0.562.

- **Personalization helps consistently, but by a small amount.** The per-creator offset beats the global RF in 4/4 CV folds; per-creator slopes of `trends`, `form` and `emotions` beat both the offset and a copy with shuffled features. These groups did not help the *global* model because their effect has different signs for different creators. The ranking from CV holds on test.
- **A measured ceiling, not "TikTok is random".** About 75% of the variance of log-views is *which creator*; within a creator the model explains about 9–10%. The rest needs data we do not have (the video itself, retention, the first hours of distribution).
- **SHAP (exact TreeSHAP on 800 test videos of 412 creators):** account momentum (likes, follower change) dominates. Among things a creator controls: longer on-screen text and descriptions, more hashtags than usual, shorter videos and not over-posting go with more views. The 5 focus creators show the same top features in a different order and with different signs (material for the qualitative analysis).
- **Advice only where it holds up.** A personal slope becomes advice only if it beats 19 within-creator shuffles; on test, creators with such advice gain from it more often than creators without, in all five groups. 965 of 1,437 creators get no advice at all.
- **LLM layer (NB18).** The LLM (Gemini Flash-Lite by default; Groq, Claude or templates via one line in the config) only rephrases checked facts; every sentence is checked for numbers, features and direction, with a template fallback. 76 tips for 24 creators, none rejected by the check; ~15% have Ukrainian style issues the checks do not catch.

<p align="center">
  <img src="results/figures/nb17_shap_importance.png" width="48%">
  <img src="results/figures/nb17_focus_profiles.png" width="48%">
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
| 13 | [New features](notebooks/13-new-features.ipynb) | Follower growth, sound/hashtag trends, hooks (zero-shot labels) | |
| 14 | [Form / drift in the harness](notebooks/14-form-drift-harness.ipynb) | Form and drift groups on `target_rel`; both rejected | |
| 15 | [Ablation](notebooks/15-ablation.ipynb) | Final global feature set: `timing`, `transcript`, `hashtags` dropped | |
| 16 | [Per-creator](notebooks/16-per-creator.ipynb) | Global RF + per-creator offset and slopes vs shuffled controls, business metrics, reliability of advice | |
| 17 | [Final model and SHAP](notebooks/17-final-model-shap.ipynb) | The one evaluation on test, SHAP, 5 focus creators, advice from checked facts | |
| 18 | [LLM advice](notebooks/18-llm-advice-examples.ipynb) | LLM rephrasing with automatic checks; pre-generated advice for the demo | |

Full index with outputs of every notebook: [`notebooks/README.md`](notebooks/README.md). Notebooks 04–07 use the old random split and are kept as a record of the midterm. All notebooks are committed with outputs, so results are visible without running them.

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

## Demo

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Reads only committed files from `results/`: no data download, no training, no API key or internet. Four tabs: test metrics and global SHAP, a creator's SHAP profile vs the global one, personal advice from checked facts (LLM texts pre-generated in NB18), and a per-video prediction with its SHAP explanation. Details: [`app/README.md`](app/README.md).

<p align="center">
  <img src="docs/demo/demo_shap_profile.png" width="48%">
  <img src="docs/demo/demo_advice.png" width="48%">
</p>

## Repository structure

```
├── src/creator_analytics/   # all reusable code: data, targets, features, models, evaluation
├── notebooks/               # 01–18, the analysis narrative
├── tests/                   # pytest tests
├── scripts/                 # data download, ablation run
├── config/default.yaml      # paths, split, CV and feature settings
├── results/                 # metrics, leaderboard, figures
├── app/                     # Streamlit demo on the final model (no training, no key)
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
