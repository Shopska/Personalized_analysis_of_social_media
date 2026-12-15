"""Creator analytics demo on the final model (NB16–NB18).

Run from the project root:
    streamlit run app/streamlit_app.py

Reads only files committed in ``results/`` — no training, no raw data, no API key:
    final_test_metrics.csv              test metrics of every variant (NB17)
    final_test_predictions.parquet      y, global RF and +offset prediction per test video
    shap_final_test.parquet             exact TreeSHAP of the final global RF (800 test videos)
    shap_final_X.parquet                feature values of the same videos
    shap_final_importance.csv           global mean |SHAP|, direction, description
    per_creator_reliability_final.csv   personal slopes that passed the permutation test
    advice_examples.json                pre-generated advice (NB18)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))

from creator_analytics.features import describe_feature  # noqa: E402
from creator_analytics.recommend import (  # noqa: E402
    build_advice,
    load_advice_examples,
    load_advice_inputs,
)

REQUIRED = [
    "final_test_metrics.csv",
    "final_test_predictions.parquet",
    "shap_final_test.parquet",
    "shap_final_importance.csv",
]
ID_COLS = ["video_id", "author_id", "y", "pred"]

VARIANT_UK = {
    "A1_zero": "«Звичайне відео» (прогноз 0)",
    "A3_recent_median": "Медіана останніх 10 відео",
    "global_RF": "Глобальний RF",
    "global_RF+offset": "Глобальний RF + зсув креатора",
    "global_RF+offset+hooks": "+ персональні нахили: хуки",
    "global_RF+offset+trends": "+ персональні нахили: тренди",
    "global_RF+offset+form": "+ персональні нахили: форма",
    "global_RF+offset+emotions": "+ персональні нахили: емоції",
    "global_RF+offset+timing": "+ персональні нахили: час публікації",
    "global_RF+offset+all": "+ персональні нахили: усі групи",
}


# ------------------------------------------------------------------ #
# Loaders                                                             #
# ------------------------------------------------------------------ #


@st.cache_data
def load_tables(root: str) -> dict:
    r = Path(root) / "results"
    preds = pd.read_parquet(r / "final_test_predictions.parquet")
    preds["author_id"] = preds["author_id"].astype(str)
    shap = pd.read_parquet(r / "shap_final_test.parquet")
    shap["author_id"] = shap["author_id"].astype(str)
    x_path = r / "shap_final_X.parquet"
    X = pd.read_parquet(x_path) if x_path.exists() else None
    imp = pd.read_csv(r / "shap_final_importance.csv")
    imp["rank"] = np.arange(1, len(imp) + 1)
    metrics = pd.read_csv(r / "final_test_metrics.csv")
    rel_path = r / "per_creator_reliability_final.csv"
    n_train = None
    if rel_path.exists():
        rel = pd.read_csv(rel_path, usecols=["author_id", "n_train"])
        n_train = rel.groupby(rel["author_id"].astype(str))["n_train"].max()
    return {
        "preds": preds,
        "shap": shap,
        "X": X,
        "imp": imp,
        "metrics": metrics,
        "n_train": n_train,
    }


@st.cache_data
def load_examples(root: str) -> dict | None:
    """Pre-generated advice (NB18); no key or internet needed."""
    return load_advice_examples(Path(root) / "results" / "advice_examples.json")


@st.cache_resource
def load_facts_inputs(root: str) -> dict:
    """Checked facts for creators that are not in advice_examples.json (templates only)."""
    return load_advice_inputs(Path(root) / "results")


# ------------------------------------------------------------------ #
# Helpers                                                             #
# ------------------------------------------------------------------ #


def pct(log_value: float) -> str:
    """Log-views difference → '+12 %' (views relative to the creator's median)."""
    return f"{(np.expm1(log_value)) * 100:+.0f} %"


def label(feature: str, n: int = 48) -> str:
    try:
        text = describe_feature(feature) or feature
    except Exception:
        text = feature
    text = text.replace(", log1p", "").replace(", log scale", "")
    return text if len(text) <= n else text[: n - 1] + "…"


def barh(names: list[str], values: list[float], title: str, xlabel: str, signed: bool = False):
    fig, ax = plt.subplots(figsize=(6, 0.38 * len(names) + 1.2))
    if signed:
        colors = ["#2E7D32" if v >= 0 else "#C62828" for v in values]
    else:
        colors = "#1565C0"
    ax.barh([label(n) for n in names][::-1], values[::-1], color=colors[::-1] if signed else colors)
    if signed:
        ax.axvline(0, color="gray", lw=0.8)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def show(fig) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# ------------------------------------------------------------------ #
# Tabs                                                                #
# ------------------------------------------------------------------ #


def tab_model(t: dict) -> None:
    st.subheader("Фінальна модель на тестових даних")
    st.markdown(
        "Тест використано **один раз** (NB17): усі рішення приймались на хронологічній "
        "крос-валідації. Таргет — log-перегляди на 14-й день мінус медіана креатора, тобто "
        "*наскільки відео краще чи гірше за звичне для цього креатора*."
    )
    m = t["metrics"].copy()
    m["Модель"] = m["variant"].map(VARIANT_UK).fillna(m["variant"])
    show_cols = {
        "rmse": "RMSE ↓",
        "r2": "R² ↑",
        "auc_beats_median": "AUC «краще за медіану» ↑",
        "top25_hit_rate": "Влучання в топ-25 % ↑",
    }
    table = m[["Модель", *show_cols]].rename(columns=show_cols).set_index("Модель")
    st.dataframe(table.style.format("{:.3f}"), width="stretch")
    base = float(m["base_rate"].dropna().iloc[0]) if "base_rate" in m else None
    if base is not None:
        st.caption(
            f"Влучання в топ-25 %: частка відео з верхньої чверті прогнозів креатора, які "
            f"справді перевищили його медіану (випадково — {base:.0%}). "
            f"Тестових відео: {int(m['n_test'].iloc[0]):,}."
        )

    st.markdown("#### Що найбільше впливає на прогноз (SHAP, глобально)")
    imp = t["imp"].head(15)
    c1, c2 = st.columns([3, 2])
    with c1:
        show(
            barh(
                imp["feature"].tolist(),
                imp["mean_abs_shap"].tolist(),
                "Топ-15 ознак за середнім |SHAP|",
                "середній |SHAP| (log-перегляди)",
            )
        )
    with c2:
        st.markdown(
            "- **Стан акаунта домінує**: лайки, приріст лайків за тиждень, зміна підписників. "
            "Це про те, *хто зараз на підйомі*, а не що змінити у відео.\n"
            "- **Що контролює креатор**: довший текст на екрані та опис, більше хештегів, "
            "ніж зазвичай, коротші відео і не надто часті публікації.\n"
            "- **Стеля**: ~75 % різниці у переглядах — це *який креатор*; усередині "
            "креатора модель пояснює ~9 %."
        )


def tab_profile(t: dict, aid: str, name: str) -> None:
    st.subheader(f"{name}: SHAP-профіль проти глобальної картини")
    rows = t["shap"][t["shap"]["author_id"] == aid]
    if rows.empty:
        st.info(
            "SHAP пораховано для вибірки з 800 тестових відео (412 креаторів), і цього "
            "креатора в ній немає. Увімкніть у бічній панелі фільтр «лише креатори з "
            "SHAP-профілем»."
        )
        return
    feats = [c for c in t["shap"].columns if c not in ID_COLS]
    vals = rows[feats]
    prof = pd.DataFrame({"mean_abs": vals.abs().mean(), "signed": vals.mean()})
    prof = prof.sort_values("mean_abs", ascending=False).head(10)
    prof["rank_global"] = prof.index.map(t["imp"].set_index("feature")["rank"])

    c1, c2 = st.columns(2)
    with c1:
        show(
            barh(
                prof.index.tolist(),
                prof["signed"].tolist(),
                f"Середній SHAP на відео креатора ({len(rows)} відео)",
                "+ піднімає прогноз, − опускає",
                signed=True,
            )
        )
    with c2:
        g = t["imp"].head(10)
        show(
            barh(
                g["feature"].tolist(),
                g["mean_abs_shap"].tolist(),
                "Глобальний топ-10",
                "середній |SHAP|",
            )
        )
    common = len(set(prof.index[:5]) & set(t["imp"]["feature"].head(5)))
    k1, k2, k3 = st.columns(3)
    k1.metric("Відео креатора в SHAP-вибірці", len(rows))
    k2.metric("Збіг топ-5 з глобальним", f"{common}/5")
    own = prof[prof["rank_global"] > 15]
    k3.metric("Ознак з топ-10 поза глобальним топ-15", len(own))
    if len(own):
        st.caption(
            "Специфічне для креатора: "
            + "; ".join(f"{label(f)} (глобально #{int(r)})" for f, r in own["rank_global"].items())
        )
    st.caption("SHAP у log-переглядах відносно медіани креатора: 0.1 ≈ +10 % переглядів.")


def tab_advice(examples: dict | None, aid: str) -> None:
    st.subheader("💡 Персональні поради")
    box = (
        "<div style='background:#f0f4ff;padding:12px 16px;border-left:4px solid {c};"
        "border-radius:4px;margin:8px 0'><b>{i}.</b> {t}</div>"
    )
    cached = examples["by_author"].get(aid) if examples else None
    if cached is not None:
        items = cached["items"]
        meta = examples["meta"]
        st.caption(
            f"Готові тексти з `results/advice_examples.json` (провайдер: "
            f"{meta.get('provider', '?')}, {meta.get('generated_at', '')[:10]}). Кожне "
            "речення LLM автоматично перевірене на числа, ознаки й напрям; якщо перевірка "
            "не пройшла — шаблон."
        )
    else:
        adv = build_advice(aid, load_facts_inputs(str(ROOT)), use_llm=False)
        items = [
            {"text": txt, "source": "none" if adv.source == "none" else "template", "fact": None}
            for txt in adv.items
        ]
        for it, f in zip(items, adv.facts):
            it["fact"] = {
                "source": f.source,
                "effect_pct": f.effect_pct,
                "n_videos": f.detail.get("n_train") or f.detail.get("n_videos"),
            }
        st.caption("Цього креатора немає серед готових прикладів — показано шаблонні поради.")

    for i, it in enumerate(items, 1):
        color = {"llm": "#1565C0", "template": "#6D4C41"}.get(it["source"], "#9E9E9E")
        st.markdown(box.format(c=color, i=i, t=it["text"]), unsafe_allow_html=True)

    facts = [it["fact"] for it in items if it.get("fact")]
    if facts:
        with st.expander("🔎 На яких перевірених фактах це базується"):
            st.dataframe(
                pd.DataFrame(facts).drop(columns=["template", "id"], errors="ignore"),
                width="stretch",
            )
            st.caption(
                "Синя смуга — текст LLM, коричнева — шаблон. Особисті факти пройшли "
                "перестановковий тест (p ≤ 0.05 проти 19 перемішувань), SHAP-факти — з "
                "фінальної глобальної моделі. Відсоток — середня різниця переглядів."
            )
    st.caption(
        "Поради — це закономірності в даних, які варто перевірити експериментом, а не "
        "гарантія результату. 965 з 1 437 креаторів не отримують порад: у них нічого не "
        "пройшло перевірку надійності."
    )


def tab_video(t: dict, aid: str) -> None:
    st.subheader("🎬 Прогноз для тестового відео")
    preds = t["preds"][t["preds"]["author_id"] == aid].reset_index(drop=True)
    if preds.empty:
        st.info("Для цього креатора немає тестових відео.")
        return
    shap_rows = t["shap"][t["shap"]["author_id"] == aid].reset_index(drop=True)
    pool = shap_rows if not shap_rows.empty else preds
    key = f"video_{aid}"
    if key not in st.session_state:
        st.session_state[key] = 0
    if st.button("🔀 Інше відео"):
        st.session_state[key] = int(np.random.randint(0, len(pool)))
    i = st.session_state[key] % len(pool)
    vid = pool.iloc[i]["video_id"]
    row = preds[preds["video_id"] == vid].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Фактично (відносно медіани)", pct(row["y"]))
    c2.metric("Прогноз: глобальний RF", pct(row["pred_global"]))
    c3.metric("Прогноз: + зсув креатора", pct(row["pred_offset"]))
    where = "SHAP-вибірці" if not shap_rows.empty else "тесті"
    st.caption(f"Відео {i + 1} з {len(pool)} цього креатора в {where}.")

    if shap_rows.empty:
        st.info("SHAP для окремого відео є лише для креаторів із SHAP-вибірки (800 відео).")
        return
    feats = [c for c in t["shap"].columns if c not in ID_COLS]
    sv = shap_rows.iloc[i][feats].astype(float)
    top = sv.abs().sort_values(ascending=False).head(10).index.tolist()
    c1, c2 = st.columns([1, 1])
    with c1:
        show(
            barh(
                top,
                [sv[f] for f in top],
                "Що підняло (зелене) чи опустило (червоне) прогноз",
                "SHAP, log-перегляди",
                signed=True,
            )
        )
    with c2:
        X = t["X"]
        if X is not None:
            xv = X[X["video_id"] == vid]
            if not xv.empty:
                st.markdown("**Значення цих ознак у відео**")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "ознака": [label(f, 34) for f in top],
                            "значення": [float(xv.iloc[0][f]) for f in top],
                            "SHAP": [sv[f] for f in top],
                        }
                    ).style.format({"значення": "{:.2f}", "SHAP": "{:+.3f}"}),
                    hide_index=True,
                    width="stretch",
                )


# ------------------------------------------------------------------ #
# Main                                                                #
# ------------------------------------------------------------------ #


def main() -> None:
    st.set_page_config(page_title="Creator Analytics", page_icon="📊", layout="wide")

    missing = [f for f in REQUIRED if not (RESULTS / f).exists()]
    if missing:
        st.error(
            "Немає файлів фінальної моделі в `results/`: "
            + ", ".join(missing)
            + ". Їх створює `scripts/run_final_model.py` (ноутбук 17)."
        )
        st.stop()

    t = load_tables(str(ROOT))
    examples = load_examples(str(ROOT))
    with_advice = set(examples["by_author"]) if examples else set()
    with_shap = set(t["shap"]["author_id"])
    n_test = t["preds"].groupby("author_id").size()
    all_ids = sorted(n_test.index)
    names = {aid: f"Креатор {i + 1:04d}" for i, aid in enumerate(all_ids)}

    with st.sidebar:
        st.title("📊 Creator Analytics")
        st.caption(
            "Персоналізований аналіз перформансу TikTok-креаторів: глобальний Random Forest, "
            "персональні поправки, SHAP і перевірені поради."
        )
        mode = st.radio(
            "Показати креаторів",
            ["з готовими порадами", "з SHAP-профілем", "усіх"],
            index=0 if with_advice else 1,
        )
        if mode == "з готовими порадами" and with_advice:
            ids = [a for a in all_ids if a in with_advice]
        elif mode == "з SHAP-профілем":
            ids = [a for a in all_ids if a in with_shap]
        else:
            ids = all_ids

        def fmt(aid: str) -> str:
            tags = ("💡" if aid in with_advice else "") + ("🔍" if aid in with_shap else "")
            return f"{names[aid]} · {n_test[aid]} тест. відео {tags}"

        aid = st.selectbox("Креатор", ids, format_func=fmt)
        k1, k2 = st.columns(2)
        k1.metric("Тестових відео", int(n_test[aid]))
        if t["n_train"] is not None and aid in t["n_train"].index:
            k2.metric("Навчальних відео", int(t["n_train"][aid]))
        st.caption("💡 є готові поради · 🔍 є у SHAP-вибірці. ID креаторів не показуються.")

    tabs = st.tabs(["📈 Модель", "🔍 SHAP-профіль", "💡 Поради", "🎬 Відео"])
    with tabs[0]:
        tab_model(t)
    with tabs[1]:
        tab_profile(t, aid, names[aid])
    with tabs[2]:
        tab_advice(examples, aid)
    with tabs[3]:
        tab_video(t, aid)


if __name__ == "__main__":
    main()
