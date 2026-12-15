# app/

Streamlit demo: SHAP profile of a creator, recommendations and per-video explanations.

## What Streamlit is

[Streamlit](https://streamlit.io/) turns a plain Python script into an interactive web
app — no HTML/JS/frontend framework needed. You write normal Python, call functions
like `st.selectbox(...)` or `st.bar_chart(...)` to render widgets, and Streamlit
reruns your script top-to-bottom whenever the user interacts with something. That's
the whole model: it's why `streamlit_app.py` reads like a script, not a web server.

This project uses it to let you click through SHAP-based creator profiles — a much
faster way to explore what the global model learned than reading tables in a notebook.

## How to run it

```bash
source .venv/bin/activate   # if you haven't already (created by `make setup`)
streamlit run app/streamlit_app.py
```

Opens at `http://localhost:8501`. Stop it with `Ctrl+C`.

**Prerequisites**: the app reads `models/global_xgb.joblib`, `data/processed/dataset_index.parquet` and files from `results/`. Run `make reproduce` and notebook 03 first.

> **Status: outdated, will be rebuilt.** The demo still uses the midterm global XGBoost (`models/global_xgb.joblib`) trained on the old random split, and `results/shap_global_test.parquet` comes from an earlier version of the pipeline. The current best global model is the Random Forest on the chronological split (see the root README). The demo will be updated after the final feature set and the per-creator models are ready (steps 7–8 in [`docs/plan.md`](../docs/plan.md)); it is optional for the defense.

The app degrades gracefully when optional artefacts are missing:
- `results/shap_global_test.parquet` missing → SHAP tabs show an info message
- `results/predictions_global.parquet` missing → Video tab shows an info message

**Recommendations need no API key.** The Рекомендації tab reads pre-generated advice
from `results/advice_examples.json` (notebook 18 / `scripts/generate_advice_examples.py`),
so the demo works offline and cannot hit a rate limit during a presentation. For creators
not in that file it shows the template sentences built from the same checked facts.
To regenerate the file with an LLM, put a key into `.env` (see `.env.example`) and run
`python scripts/generate_advice_examples.py` (provider: `llm.provider` in the config).

## What's in the three tabs

### Tab 1 — SHAP-профіль

Shows the top 5 SHAP features for the selected creator (from the global model's
SHAP values filtered to that creator's test videos) alongside the global top 5.

### Tab 2 — Рекомендації

Up to 5 tips in Ukrainian, built only from facts that passed a check
(`recommend.build_advice`): reliable per-creator slopes (permutation test, NB16/NB17)
and SHAP gaps / strengths of the final global model, each framed as an experiment.
The sidebar switch "Лише креатори з готовими порадами" lists the creators in
`results/advice_examples.json`. Blue bar = LLM text that passed the automatic check,
brown = template sentence, grey = "no reliable advice" for this creator. The expander
shows the facts behind each tip (effect in %, p-value, number of videos).

The LLM receives only these facts as JSON; every sentence it returns is re-checked
(numbers, features, direction, wording) and replaced by its template if it fails.

### Tab 3 — Відео

Picks a random held-out test video for the selected creator and shows predicted vs
actual relative engagement (from the global XGBoost model). A signed SHAP bar chart
shows which features pushed the prediction up (green) or down (red) for that specific
video.

## Key implementation notes

- **Creator anonymisation** — author IDs are never shown; creators are displayed as
  "Creator 001", "Creator 002", … (sorted by author ID, deterministic across runs).
- **`@st.cache_data` / `@st.cache_resource`** — results parquets and the global XGBoost
  model are loaded once per session.
- **Guard at startup** — the app checks for the two required files
  (`models/global_xgb.joblib`, `data/processed/dataset_index.parquet`) and calls
  `st.stop()` with an informative message if either is missing.
