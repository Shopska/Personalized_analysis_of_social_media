# Plan to the Final Defense

Owners: **OK** = Olha Kaplysh, **AS** = Anastasiia Shopska.

## Status (December 2026)

Chronological split with a 14-day embargo is the main protocol (NB08–09). Step 0 baseline: global RF without emotions (NB10). Drift features did not remove the per-creator bias (NB11). The rolling target was tested (NB12): the success criterion was not met, so we keep `target_rel`. The remaining per-creator bias is a persistent creator offset, not drift; it is checked in step 8 (per-creator models).

## New target

`target_roll` = log1p(views at day 14) − median log1p(views at day 14) of the creator's last 10 videos published ≥ 14 days earlier. It shows how much better a video did than the creator's current typical video. `target_rel` stays in the config as a switch.

## Fixed before running

- **Target:** N = 10, at least 5 known videos per video, 14-day gap.
- **Success:** median per-creator |bias| on test at least halves vs `target_rel`, and the model beats predicting 0 in 4/4 CV folds.
- **Comparison:** old and new targets on the same videos, errors in log-views.
- **Reproducibility:** all runs in one environment; `n_estimators`, seed and folds fixed in the harness; the baseline is recomputed after any environment change (Colab vs local noise reaches 0.003 RMSE per fold).

## Step 7 rule (fixed before running)

- **Baseline:** step-0 features (no emotions) + `follower_growth` (kept at step 6), per-fold preprocessing, the same 4 chrono folds; baseline and every candidate in one run, one environment.
- **Ablation:** remove one group at a time. Δ = RMSE without the group − baseline RMSE, per fold.
- **Drop a group** if the mean Δ ≤ 0 and Δ > 0 in at most 1 of 4 folds: the group adds nothing stable, so the simpler model wins. Otherwise keep it.
- **Check:** if two or more groups are dropped, score the baseline minus all of them together; if that is worse in 3 or more folds, put back the group with the largest positive mean Δ and re-check.
- **Then:** re-tune the RF on the kept set with the same folds, and write `feature_spec.json` (input of step 8).

## Stages

| # | Task | Owner |
|---|---|---|
| 1 | Merge PR #3 (NB08–NB11) into `main`, delete stale branches | OK |
| 2 | Fix the rules above | OK |
| 3 | Rolling target, leakage test, NB12 old vs new — **done — criterion not met, target_rel kept (NB12)** | AS |
| 4 | Step 0 baseline on the new target — **skipped: baseline already on target_rel** | AS |
| 5 | Form/drift groups in the harness, re-run on the new target — **done — form and drift rejected (NB14)** | AS |
| 6 | New features: follower growth, sound/hashtag trends, hooks — **done (NB13): `follower_growth` kept (ΔCV RMSE −0.0015, better in 4/4 folds); `trends` and `hooks` dropped (worse in 4/4)** | OK |
| 7 | Ablation, re-tune RF, `feature_spec.json` — **ablation done (NB15): `timing`, `transcript`, `hashtags` dropped, 10 groups kept (CV RMSE 0.9971 → 0.9965); re-tune and `feature_spec.json` next** | OK |
| 8 | Per-creator vs global, emotions in per-creator, SHAP — **per-creator done (NB16, run 2 on top of step 7): creator offset beats the global RF in 4/4 folds (ΔRMSE −0.0061); `trends`, `form`, `emotions` = personal, `timing` weak signal, `hooks` no; AUC «beats creator median» 0.59, top-quarter hit rate 62 % vs 55 %; reliable per-creator advice above chance but not yet confirmed on val. SHAP + LLM layer: code ready (NB17: final global RF on all train → one test evaluation, reliability of personal advice on test, exact TreeSHAP, `recommend.build_advice` from checked facts only); run pending. LLM layer done (NB18): 24 creators generated, 67/76 tips (88 %) from Gemini Flash-Lite, none rejected by the fact checks; ~11 with language issues found by hand (stricter rules drafted, not applied)** | OK |
| 9 | README, report (incl. negative NB10/NB11 result), slides, poster | OK |

## LLM layer: rules (NB18)

- **Role of the LLM:** rephrasing only. Input = JSON of checked facts per creator (feature in Ukrainian, direction, effect in % of views, p-value, number of videos, template sentence). Facts = reliable personal slopes of step-8 groups (permutation test) + SHAP gaps / strengths of the final RF on actionable features. Creators without such facts get the "no reliable advice" text and no LLM call.
- **Prompt:** no new features, numbers, reasons or examples; keep the direction; every tip framed as an experiment; no "гарантує / призводить / вірусний".
- **Automatic check of every sentence** (`recommend.check_item`): numbers ⊆ {effect %, n videos}; the effect % present and every % equal to it; no concept (feature) outside the fact (concept dictionary, snake_case codes, other topic names, other emotions); direction word; experiment wording (strength → "keep"); banned words; ≤ 450 chars. A failed sentence → its template, the reason stored.
- **Provider:** `llm.provider` in `config/default.yaml` (gemini | groq | anthropic | templates), one line.
- **Defense:** advice generated once into `results/advice_examples.json` (40 creators with facts + 5 without); the demo reads the file — no key, no internet, no rate limit. Report: share of LLM sentences accepted and the rejection reasons (from the file's `meta` and `rejected_llm_because`).

## Step 8: rules fixed before running (NB16)

- **Question:** do `hooks`, `trends`, `form`, `emotions`, `timing` (all rejected for the global RF) help individual creators?
- **Model:** global RF (step-0 features + `follower_growth`, minus `timing`/`transcript`/`hashtags` dropped in step 7) → residuals (OOB on train) → per creator: `M0` = shrunk offset `sum(r)/(n+5)`; `+g` = offset + ridge slopes on group *g*, standardised within the creator, one `alpha` for all (chosen on fold 1; run 1: 3…300, 300 won everywhere; run 2: 10…10 000).
- **Control:** `+g_shuffled` = the same features permuted within the creator's train rows (3 shuffles, averaged).
- **Verdict:** `personal` if `+g` beats `M0` and `+g_shuffled` in RMSE in 4/4 CV folds; `weak_signal` if it only beats `+g_shuffled` in 4/4; `no` otherwise. Also reported on folds 2–4 only (alpha chosen on fold 1).
- **Advice:** per-creator slopes from fold 4 (`results/per_creator_coefs.csv`).
- Same chrono folds, embargo and per-fold preprocessing as steps 0–6; test split untouched.
