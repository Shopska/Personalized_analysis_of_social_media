"""Recommendations for a creator, built only from facts that passed a check.

Two sources of facts (notebook 17, plan step 8):

1. **Personal slopes** (``results/per_creator_reliability_final.csv``, else the CV
   version ``per_creator_reliability.csv``): per-creator ridge slopes on the residuals
   of the global RF. Only slopes flagged ``reliable`` are used: larger in absolute value
   than the slopes on 19 shuffles of the same creator's videos (permutation test,
   p = 0.05). Creators without such slopes get **no** personal advice.
2. **SHAP of the final global RF** (``results/shap_final_test.parquet`` +
   ``shap_final_importance.csv``): for features the creator can change (``ACTIONABLE``)
   and whose effect is monotone (|Spearman(value, SHAP)| ≥ ``min_direction``), the
   creator's mean SHAP says whether their usual value costs or helps them in the model.

Each fact carries its numbers and a template sentence. The LLM (optional; provider in
``config/default.yaml`` → ``llm.provider``: gemini | groq | anthropic | templates, see
``llm.py``) gets only the facts as JSON and rephrases them as experiments. Every
sentence of its answer is checked by :func:`check_item` (numbers and % = the fact's,
no feature outside the fact, direction, experiment wording, no causal / hype words);
a sentence that fails is replaced by its template. No key → templates.

For the demo the advice is generated once (``scripts/generate_advice_examples.py``,
notebook 18) into ``results/advice_examples.json``; the app only reads that file.

Public API:
    load_advice_inputs(results_dir)        -> dict of the frames above (missing → None)
    personal_facts(reliability, author_id)  -> list[Fact]
    shap_facts(shap_values, importance, author_id) -> list[Fact]
    collect_facts(author_id, inputs)        -> list[Fact] (personal first, then SHAP)
    check_item(text, fact)                  -> list of problems (empty = accepted)
    build_advice(author_id, inputs, use_llm=True, client=None) -> Advice
    load_advice_examples(path)              -> pre-generated advice by author_id

The older ``build_shap_context`` / ``get_recommendations`` (SHAP of the random-split
model) are kept below for the current Streamlit demo.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from creator_analytics.features import describe_feature

_STABILITY_FALLBACK_N_TRAIN = 150


@dataclass
class ShapContext:
    """Summary of a creator's feature profile derived from the global model's SHAP values."""

    author_id: str
    n_train: int
    n_test: int
    size_bin: str
    # Top features for this creator's test videos (global model SHAP, filtered to creator)
    top_features: list[dict]
    # Global top-5 feature names (averaged across all test videos)
    global_top_features: list[str]
    overlap_with_global: int
    is_stable: bool  # False when n_train < threshold


def build_shap_context(
    author_id: str,
    creator_shap_rows: pd.DataFrame | None,
    global_importance: pd.DataFrame,
    n_train: int,
    n_test: int,
    size_bin: str,
    top_n: int = 5,
) -> ShapContext:
    """Build a ShapContext for one creator using global-model SHAP values.

    Parameters
    ----------
    creator_shap_rows:
        Rows of shap_global_test.parquet for this creator's test videos.
        Each column is a feature, each row a video.  May be None or empty
        if SHAP has not been computed yet — the context is still valid but
        top_features will be empty.
    global_importance:
        DataFrame with columns ['feature', 'mean_abs_shap'] sorted descending,
        computed over all test videos.
    """
    top_feats: list[dict] = []

    if creator_shap_rows is not None and len(creator_shap_rows) > 0:
        creator_mean_abs = creator_shap_rows.abs().mean()
        creator_mean_signed = creator_shap_rows.mean()
        top_series = creator_mean_abs.sort_values(ascending=False).head(top_n)
        for fname, mean_abs in top_series.items():
            signed = float(creator_mean_signed.get(fname, 0.0))
            direction: str | None = "+" if signed > 0 else "-"
            raw_label = describe_feature(str(fname))
            label = raw_label[:60] if len(raw_label) > 60 else raw_label
            top_feats.append(
                {
                    "feature": str(fname),
                    "label": label,
                    "mean_abs_shap": float(mean_abs),
                    "direction": direction,
                }
            )

    global_top5 = global_importance.head(5)["feature"].tolist()
    creator_top_names = [f["feature"] for f in top_feats]
    overlap = len(set(creator_top_names) & set(global_top5))

    return ShapContext(
        author_id=author_id,
        n_train=n_train,
        n_test=n_test,
        size_bin=size_bin,
        top_features=top_feats,
        global_top_features=global_top5,
        overlap_with_global=overlap,
        is_stable=n_train >= _STABILITY_FALLBACK_N_TRAIN,
    )


# ------------------------------------------------------------------ #
# LLM-based recommendations                                           #
# ------------------------------------------------------------------ #

_SYSTEM_PROMPT = """\
Ти — аналітик даних, який допомагає TikTok-креатору зрозуміти свою контент-стратегію \
на основі аналізу ML-моделі.

Обов'язкові правила:
1. Ніколи не обіцяй конкретну кількість переглядів, підписників або охоплення.
2. Використовуй «асоціюється з», а не «призводить до» чи «гарантує».
3. Якщо результатів мало — скажи про це прямо.
4. Рекомендації мають бути конкретними й дієвими, без загальних слів.
5. Відповідай виключно українською мовою.
"""


def _build_llm_prompt(ctx: ShapContext) -> str:
    lines = [
        "Статистика креатора:",
        f"  Навчальних відео: {ctx.n_train}  |  Група розміру: {ctx.size_bin}",
    ]

    if not ctx.is_stable:
        lines.append(
            f"\n⚠️ НЕСТАБІЛЬНІСТЬ: менше {_STABILITY_FALLBACK_N_TRAIN} навч. відео. "
            "Зроби застереження про ненадійність у кожній рекомендації."
        )

    if ctx.top_features:
        lines.append(
            "\nНайважливіші ознаки цього креатора "
            f"(з глобальної моделі, топ-{len(ctx.top_features)}):"
        )
        for i, f in enumerate(ctx.top_features, 1):
            dir_str = ""
            if f["direction"] == "+":
                dir_str = " → вищі значення асоціюються з кращим результатом"
            elif f["direction"] == "-":
                dir_str = " → нижчі значення асоціюються з кращим результатом"
            lines.append(f"  {i}. {f['feature']} («{f['label']}»){dir_str}")
    else:
        lines.append(
            "\nДані SHAP для окремих відео ще не пораховані. Використай глобальні топ-5 ознак."
        )

    global_str = ", ".join(ctx.global_top_features)
    lines.append(f"\nГлобальні топ-5 ознак: {global_str}")
    if ctx.top_features:
        lines.append(
            f"Збіг з глобальними топ-5: {ctx.overlap_with_global}/5 "
            f"({'унікальний профіль' if ctx.overlap_with_global <= 1 else 'схожий на середній'})"
        )
    lines.append(
        "\nДай 2–4 конкретні рекомендації. "
        "Формат: одне речення-суть + одне речення-обґрунтування. "
        "Без кліше про «автентичність» та «регулярність»."
    )
    return "\n".join(lines)


def _call_llm(ctx: ShapContext) -> list[str]:
    try:
        import anthropic
    except ImportError:
        raise RuntimeError("anthropic package not installed")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=800,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _build_llm_prompt(ctx)}],
    )
    text = response.content[0].text.strip()
    import re

    items = [s.strip() for s in re.split(r"\n{2,}|\n(?=\d+[\.\)])", text) if s.strip()]
    return items[:4] if items else [text]


# ------------------------------------------------------------------ #
# Template fallback                                                    #
# ------------------------------------------------------------------ #


def _fallback_recommendations(ctx: ShapContext) -> list[str]:
    recs: list[str] = []

    features_to_use = (
        ctx.top_features
        if ctx.top_features
        else [
            {"feature": f, "label": describe_feature(f), "direction": None}
            for f in ctx.global_top_features[:3]
        ]
    )

    for feat in features_to_use[:3]:
        label = feat["label"]
        if feat.get("direction") == "+":
            recs.append(
                f"Вищі значення показника «{label}» асоціюються з кращими результатами "
                f"у твоїх відео — зверни на нього увагу при плануванні контенту."
            )
        elif feat.get("direction") == "-":
            recs.append(
                f"Нижчі значення показника «{label}» асоціюються з кращими результатами "
                f"у твоїх відео — розглянь, як це можна оптимізувати."
            )
        else:
            recs.append(
                f"Показник «{label}» є одним з найважливіших для твоїх відео — "
                f"проаналізуй, як він змінюється між твоїми найуспішнішими і найменш "
                f"успішними публікаціями."
            )

    if not ctx.is_stable:
        recs.append(
            f"⚠️ У тебе {ctx.n_train} навчальних відео — цього недостатньо для стабільних "
            f"інсайтів. Ці закономірності можуть змінитися з накопиченням більшої кількості "
            f"відео; не роби різких змін стратегії на основі лише цих даних."
        )

    return recs[:4]


# ------------------------------------------------------------------ #
# Public entry point                                                   #
# ------------------------------------------------------------------ #


def get_recommendations(ctx: ShapContext, use_llm: bool = True) -> list[str]:
    """Return 2–4 Ukrainian recommendation strings for a creator.

    Uses Claude API if ``use_llm=True`` and ``ANTHROPIC_API_KEY`` is set;
    otherwise falls back to deterministic templates.
    """
    if use_llm and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return _call_llm(ctx)
        except Exception:
            pass
    return _fallback_recommendations(ctx)


# ================================================================== #
# Advice from checked facts (notebook 17)                             #
# ================================================================== #

# Ukrainian names, phrased so that "більше <name>" reads naturally.
FEATURE_UK: dict[str, str] = {
    "duration_log": "тривалості відео",
    "created_by_ai": "відео, позначених як створені ШІ",
    "log_hours_since_prev": "паузи між публікаціями",
    "videos_prev_1d": "публікацій за попередню добу",
    "videos_prev_7d": "публікацій за попередній тиждень",
    "has_desc": "відео з описом",
    "desc_len_log": "тексту в описі",
    "desc_n_words": "слів в описі",
    "desc_n_emojis": "емодзі в описі",
    "desc_n_mentions": "@-згадок в описі",
    "desc_has_question": "питань в описі",
    "n_hashtags": "хештегів",
    "has_sticker_text": "тексту на екрані",
    "sticker_len_log": "тексту на екрані",
    "has_transcript": "мовлення у відео",
    "original_sound": "власного оригінального звуку",
    "sound_prev_uses_log": "популярних (часто використаних) звуків",
    "sound_prev_authors_log": "звуків, які вже використали багато креаторів",
    "sound_prev_7d_log": "звуків, популярних цього тижня",
    "creator_reused_sound": "повторного використання своїх звуків",
    "publish_hour": "публікацій пізніше протягом дня",
    "is_weekend": "публікацій у вихідні",
    "hashtag_uses_7d_max_log": "дуже популярних цього тижня хештегів",
    "hashtag_uses_7d_mean_log": "популярних цього тижня хештегів",
    "sound_d1_med_log": "звуків, з якими інші відео зараз добре стартують",
    "hashtag_d1_med_log": "хештегів, з якими інші відео зараз добре стартують",
    "sound_age_days_log": "старіших звуків",
    "hook_p_question": "хука-питання на початку",
    "hook_p_bold_claim": "сміливого твердження на початку",
    "hook_p_story": "історії на початку",
    "hook_p_direct_address": "прямого звертання до глядача на початку",
    "emotion_entropy": "змішаного емоційного тону",
    "emotion_max_vs_creator": "сильнішої за твою звичну емоції",
}
# Features a creator decides about when making or posting a video. Everything else
# (followers, growth, account history, form) describes the account, not the video.
ACTIONABLE_PREFIXES = ("topic_", "music_source_", "ratio_", "hook_p_", "dominant_emotion_")
ACTIONABLE = set(FEATURE_UK) - {"emotion_entropy"}

EMOTIONS_UK = {
    "anger": "гнів",
    "joy": "радість",
    "surprise": "здивування",
    "sadness": "сум",
    "disgust": "відраза",
    "fear": "страх",
}
# 0/1 features: "videos with X" instead of "more X"
BINARY_UK = {
    "is_weekend": "відео, опубліковані у вихідні",
    "has_desc": "відео з описом",
    "desc_has_question": "відео з питанням в описі",
    "has_sticker_text": "відео з текстом на екрані",
    "has_transcript": "відео з мовленням",
    "original_sound": "відео з власним оригінальним звуком",
    "creator_reused_sound": "відео з повторно використаним своїм звуком",
    "created_by_ai": "відео, позначені як створені ШІ",
}
BINARY_PREFIXES = ("topic_", "music_source_", "ratio_", "dominant_emotion_")

PERSONAL_FILES = ("per_creator_reliability_final.csv", "per_creator_reliability.csv")


def feature_name_uk(feature: str) -> str:
    base = feature[: -len("_vs_creator")] if feature.endswith("_vs_creator") else feature
    if base in FEATURE_UK:
        # *_vs_creator and its base are one fact for the creator (collect_facts keeps one)
        return FEATURE_UK[base]
    for pre, what in (
        ("topic_", "тематики"),
        ("music_source_", "джерела музики"),
        ("ratio_", "формату кадру"),
    ):
        if base.startswith(pre):
            return f"відео {what} «{base[len(pre):]}»"
    if base.startswith("dominant_emotion_"):
        return f"відео з переважною емоцією «{base[len('dominant_emotion_'):]}»"
    return describe_feature(feature)


def binary_name_uk(feature: str) -> str | None:
    """Name of a 0/1 feature as a kind of video ("відео з …"), else ``None``."""
    if feature in BINARY_UK:
        return BINARY_UK[feature]
    if feature.startswith("dominant_emotion_"):
        e = feature[len("dominant_emotion_") :]
        return f"відео, де переважає {EMOTIONS_UK.get(e, e)}"
    for pre, what in (
        ("topic_", "на тему"),
        ("music_source_", "з музикою з джерела"),
        ("ratio_", "у форматі"),
    ):
        if feature.startswith(pre):
            return f"відео {what} «{feature[len(pre):]}»"
    return None


def is_actionable(feature: str) -> bool:
    base = feature[: -len("_vs_creator")] if feature.endswith("_vs_creator") else feature
    return base in ACTIONABLE or base.startswith(ACTIONABLE_PREFIXES)


def _pct(log_effect: float) -> int:
    """Change of views for a change of ``log_effect`` in log-views, in %, rounded."""
    return int(round((np.exp(abs(log_effect)) - 1) * 100))


@dataclass
class Fact:
    source: str  # "personal" (checked per-creator slope) | "shap" (final global RF)
    feature: str
    name: str  # Ukrainian name
    direction: int  # +1: more of it goes with more views; -1: less
    effect_pct: int  # size of the association, % of views
    text: str  # template sentence (Ukrainian)
    detail: dict = field(default_factory=dict)


@dataclass
class Advice:
    author_id: str
    facts: list[Fact]
    items: list[str]  # what to show, one per fact (or [NO_ADVICE])
    source: str  # "llm" | "mixed" (some items fell back) | "templates" | "none"
    note: str = ""
    item_sources: list[str] = field(default_factory=list)  # "llm" | "template", per item
    problems: list[list[str]] = field(default_factory=list)  # why an LLM item was rejected
    model: str = ""  # "gemini:gemini-flash-latest", "" for templates


def load_advice_inputs(results_dir: str | Path = "results") -> dict:
    """Frames used by :func:`build_advice`; a missing file gives ``None``."""
    r = Path(results_dir)
    out: dict = {"reliability": None, "reliability_file": None}
    for name in PERSONAL_FILES:
        if (r / name).exists():
            out["reliability"] = pd.read_csv(r / name)
            out["reliability_file"] = name
            break
    sv = r / "shap_final_test.parquet"
    out["shap_values"] = pd.read_parquet(sv) if sv.exists() else None
    imp = r / "shap_final_importance.csv"
    out["importance"] = pd.read_csv(imp) if imp.exists() else None
    # personal advice only from groups that passed step 8 on the CV (NB16)
    s8 = r / "per_creator_step8.json"
    if s8.exists():
        verdicts = json.loads(s8.read_text(encoding="utf-8")).get("verdicts", [])
        out["allowed_variants"] = {
            v["variant"]
            for v in verdicts
            if v.get("verdict_all_folds") in ("personal", "weak_signal") and v["variant"] != "+all"
        }
    else:
        out["allowed_variants"] = None
    return out


def personal_facts(
    reliability: pd.DataFrame | None,
    author_id,
    max_n: int = 3,
    allowed_variants: set[str] | None = None,
    min_effect_pct: int = 2,
) -> list[Fact]:
    """Reliable per-creator slopes of ``author_id``, strongest first.

    Slopes are shrunk (ridge), so many reliable ones are tiny; a slope is used only if
    +1 SD of the feature goes with at least ``min_effect_pct`` % more / fewer views.

    ``allowed_variants`` (e.g. ``{"+trends", "+form"}``): only slopes of groups that
    passed step 8 on the CV; ``None`` = every group in the file.

    ``coef`` is the change of the relative target (log-views) for +1 SD of the feature
    in the creator's own videos.
    """
    if reliability is None or reliability.empty:
        return []
    r = reliability[
        (reliability["author_id"].astype(str) == str(author_id))
        & reliability["reliable"].astype(bool)
        & reliability["feature"].map(is_actionable)
    ]
    if allowed_variants is not None and "variant" in r.columns:
        r = r[r["variant"].isin(allowed_variants)]
    r = r.reindex(r["coef"].abs().sort_values(ascending=False).index).drop_duplicates("feature")
    facts = []
    for _, row in r.iterrows():
        if len(facts) >= max_n:
            break
        d = 1 if row["coef"] > 0 else -1
        name, pct = feature_name_uk(row["feature"]), _pct(row["coef"])
        if pct < min_effect_pct:
            continue
        kind = binary_name_uk(row["feature"])
        if kind:
            name = kind
            text = (
                f"У твоїй власній історії {kind} в середньому набирають на ~{pct}% "
                f"{'більше' if d > 0 else 'менше'} переглядів, ніж інші твої відео. Експеримент: "
                f"спробуй {'частіше' if d > 0 else 'рідше'} на кількох наступних відео й порівняй "
                "з твоїм звичним рівнем — це закономірність, а не гарантія."
            )
        else:
            text = (
                f"У твоїх власних відео: коли у відео більше {name}, ніж зазвичай у тебе, "
                f"перегляди в середньому на ~{pct}% {'вищі' if d > 0 else 'нижчі'}. Експеримент: "
                f"спробуй {'частіше' if d > 0 else 'рідше'} на кількох наступних відео й "
                "порівняй — це закономірність твоєї історії, а не гарантія."
            )
        facts.append(
            Fact(
                "personal",
                row["feature"],
                name,
                d,
                pct,
                text,
                {
                    "coef": float(row["coef"]),
                    "p_value": float(row.get("p_value", np.nan)),
                    "n_train": int(row.get("n_train", 0)),
                    "variant": row.get("variant"),
                },
            )
        )
    return facts


def shap_facts(
    shap_values: pd.DataFrame | None,
    importance: pd.DataFrame | None,
    author_id,
    max_n: int = 2,
    min_direction: float = 0.3,
    min_videos: int = 5,
    min_effect_pct: int = 1,
) -> list[Fact]:
    """What the final global RF says about the creator's usual choices.

    Only actionable features with a monotone effect (|direction| ≥ ``min_direction``)
    and only creators with ≥ ``min_videos`` explained test videos. ``mean_shap`` < 0
    with direction > 0 → the creator's videos usually have less of it than the videos
    the model expects to do well → "try more"; ``mean_shap`` > 0 → a strength to keep.
    """
    if shap_values is None or importance is None:
        return []
    mine = shap_values[shap_values["author_id"].astype(str) == str(author_id)]
    if len(mine) < min_videos:
        return []
    imp = importance.set_index("feature")
    cand = [
        f
        for f in imp.index
        if f in mine.columns and is_actionable(f) and abs(imp.at[f, "direction"]) >= min_direction
    ]
    if not cand:
        return []
    ms = mine[cand].mean()
    order = mine[cand].abs().mean().sort_values(ascending=False).index
    facts = []
    for f in order:
        pct = _pct(ms[f])
        if pct < min_effect_pct:
            continue
        d = 1 if imp.at[f, "direction"] > 0 else -1
        name = feature_name_uk(f)
        kind = binary_name_uk(f)
        if kind:
            name = kind
            if ms[f] < 0:
                text = (
                    f"Загальна модель (усі креатори) пов'язує {kind} з "
                    f"{'кращими' if d > 0 else 'гіршими'} переглядами, а в тебе таких відео "
                    f"{'мало' if d > 0 else 'багато'}: це в середньому знижує прогноз для "
                    f"твоїх відео на ~{pct}%. Експеримент: спробуй "
                    f"{'частіше' if d > 0 else 'рідше'} "
                    "на кількох наступних відео."
                )
                k = "gap"
            else:
                text = (
                    f"Сильна сторона: за загальною моделлю, твій вибір щодо «{kind}» в середньому "
                    f"підвищує прогноз для твоїх відео на ~{pct}% — варто зберегти."
                )
                k = "strength"
            facts.append(
                Fact(
                    "shap",
                    f,
                    name,
                    d,
                    pct,
                    text,
                    {
                        "mean_shap": float(ms[f]),
                        "kind": k,
                        "n_videos": len(mine),
                        "global_direction": float(imp.at[f, "direction"]),
                    },
                )
            )
            if len(facts) >= max_n:
                break
            continue
        if ms[f] < 0:
            more = d > 0
            text = (
                f"Загальна модель (усі креатори) пов'язує {'більше' if more else 'менше'} "
                f"{name} з кращими переглядами, а твої відео зазвичай з іншого боку: це в "
                f"середньому знижує прогноз для них на ~{pct}%. Експеримент: спробуй "
                f"{'більше' if more else 'менше'} {name} на кількох наступних відео."
            )
            kind = "gap"
        else:
            text = (
                f"Сильна сторона: за загальною моделлю, твій звичний рівень {name} в "
                f"середньому підвищує прогноз для твоїх відео на ~{pct}% — варто зберегти."
            )
            kind = "strength"
        facts.append(
            Fact(
                "shap",
                f,
                name,
                d,
                pct,
                text,
                {
                    "mean_shap": float(ms[f]),
                    "kind": kind,
                    "n_videos": len(mine),
                    "global_direction": float(imp.at[f, "direction"]),
                },
            )
        )
        if len(facts) >= max_n:
            break
    return facts


# ================================================================== #
# LLM layer: facts as JSON → rephrased advice → automatic check       #
# ================================================================== #
#
# The LLM (provider from config: gemini | groq | anthropic | templates, see llm.py)
# gets ONLY the checked facts as JSON. Each answer item is checked by
# :func:`check_item`; an item that fails is replaced by its template sentence, so a
# bad LLM answer can never reach the creator.

SYSTEM_PROMPT = """\
Ти допомагаєш TikTok-креатору зрозуміти результати аналізу його відео.
Тобі дають JSON зі списком перевірених фактів про ЦЬОГО креатора. Для КОЖНОГО факту \
напиши одну коротку пораду (1–2 речення) українською, на «ти».

Правила:
1. Використовуй лише те, що є у факті. Не додавай нових ознак, тем, причин, порад, \
прикладів чи чисел.
2. Єдині числа, які можна писати: effect_pct цього факту (як «~N%») і, за бажання, \
n_videos. Не пиши p-value, кількість відео для експерименту, години, дні чи інші числа.
3. Збережи напрям точно як у полі "direction" і зміст поля "template".
4. Подавай пораду як експеримент («Експеримент: спробуй … на кількох наступних відео \
й порівняй»), а не як правило. Для kind = "strength" — порадь зберегти.
5. Пиши «пов'язано з», «у середньому». Не пиши «гарантує», «призводить до», \
«обов'язково», «вірусний».
6. Не використовуй англійські назви ознак і snake_case.
7. Без кліше про «автентичність», «регулярність», «якісний контент».

Відповідай лише JSON-об'єктом:
{"advice": [{"id": <id факту>, "text": "<порада>"}, ...]} — по одному елементу на факт."""

NO_ADVICE = (
    "Для цього креатора немає порад, які пройшли перевірку надійності: на його відео "
    "жодна ознака не пов'язана з переглядами сильніше, ніж у перемішаних даних. "
    "Чесніше нічого не радити, ніж радити навмання."
)

# --- what the checker looks for ------------------------------------------------------
# Concepts a sentence can talk about. An item may mention only the concepts that its own
# fact's template mentions (so the LLM cannot bring in a feature that was not given).
CONCEPTS: dict[str, str] = {
    "duration": r"тривал|довш\w* відео|коротш\w* відео|довжин\w* відео",
    "ai": r"\bШІ\b|штучн\w* інтелект",
    "pause": r"пауз|перерв",
    "frequency": r"публікацій за |частот\w* публікац|скільки публікуєш",
    "description": r"опис",
    "emoji": r"емодзі|емоджі|смайл",
    "mention": r"згад|@",
    "hashtag": r"хештег|гештег|хэштег|#",
    "sticker": r"текст\w* на екрані|напис\w* на екрані|субтитр",
    "speech": r"мовлен|говориш|закадров|голос",
    "sound": r"звук|музик|трек|саунд|пісн",
    "hour": r"годин|протягом дня|час\w* публікац|зранку|ввечері|вечор|вранці",
    "weekend": r"вихідн|будн",
    "hook": r"хук|на початку|перш\w+ секунд",
    "question": r"питан|запитан",
    "emotion": r"емоці|емоційн|настр[оі]",
    "emo_joy": r"радіс|радісн|весел",
    "emo_anger": r"гнів|злост|злість|\bзл[аиі]\b",
    "emo_surprise": r"здивуван|несподіван",
    "emo_sadness": r"\bсум\b|сумн|смут",
    "emo_disgust": r"відраз|огид",
    "emo_fear": r"страх|страш|тривожн|ляк",
    "topic": r"темати|на тему|\bтем[аиуі]\b",
    "format": r"формат\w* кадру|у форматі|вертикальн|горизонтальн",
}
_CONCEPT_RE = {k: re.compile(v, re.IGNORECASE) for k, v in CONCEPTS.items()}
_SNAKE_RE = re.compile(r"\b[a-z]+_[a-z0-9_]+\b")
_BANNED_RE = re.compile(
    r"гарантує|гарантовано|гарантуємо|гарантую|призвод|призвед|спричин|обов['’]язково|"
    r"вірусн|100\s*%",
    re.IGNORECASE,
)
_EXPERIMENT_RE = re.compile(r"експеримент|спробу|протесту|перевір", re.IGNORECASE)
_MORE_RE = re.compile(r"частіше|більше|додава|збільш", re.IGNORECASE)
_LESS_RE = re.compile(r"рідше|менше|зменш|уника|раніше", re.IGNORECASE)
_KEEP_RE = re.compile(r"збереж|зберег|зберіга|продовж|тримай|залиш", re.IGNORECASE)
_PCT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
MAX_ITEM_CHARS = 450


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", text))


def concepts_in(text: str) -> set[str]:
    return {k for k, rx in _CONCEPT_RE.items() if rx.search(text)}


def fact_kind(f: Fact) -> str:
    return "personal" if f.source == "personal" else str(f.detail.get("kind", "gap"))


def fact_payload(f: Fact, i: int) -> dict:
    """What the LLM sees about one fact: only checked numbers, no raw data."""
    kind = fact_kind(f)
    if kind == "strength":
        direction = "зберегти як є"
    else:
        direction = "частіше / більше" if f.direction > 0 else "рідше / менше"
    out = {
        "id": i,
        "source": (
            "особиста історія креатора"
            if f.source == "personal"
            else "загальна модель на всіх креаторах"
        ),
        "kind": kind,
        "feature": f.name,
        "direction": direction,
        "effect_pct": f.effect_pct,
        "template": f.text,
    }
    if f.source == "personal":
        out["p_value"] = f.detail.get("p_value")
        out["n_videos"] = f.detail.get("n_train")
    else:
        out["n_videos"] = f.detail.get("n_videos")
    return out


def facts_json(facts: list[Fact]) -> str:
    return json.dumps(
        {"facts": [fact_payload(f, i) for i, f in enumerate(facts, 1)]},
        ensure_ascii=False,
        indent=1,
    )


def check_item(text: str, fact: Fact, known_topics: set[str] | None = None) -> list[str]:
    """Problems of one LLM sentence for ``fact`` (empty list = accepted).

    1. not empty, not too long;
    2. every number is this fact's ``effect_pct`` or its ``n_videos``; every
       percentage equals ``effect_pct``; ``effect_pct`` itself is there;
    3. no concept (feature) that this fact's template does not talk about, no
       snake_case feature codes, no topic name of another topic;
    4. the direction word matches the fact; gaps / personal facts read as an experiment;
    5. no causal or hype words ("гарантує", "призводить", "вірусний", …).
    """
    probs: list[str] = []
    t = (text or "").strip()
    if not t:
        return ["empty"]
    if len(t) > MAX_ITEM_CHARS:
        probs.append(f"too long: {len(t)} chars")
    pct = str(fact.effect_pct)
    n_vid = fact.detail.get("n_train") or fact.detail.get("n_videos")
    allowed_numbers = {pct} | ({str(int(n_vid))} if n_vid else set())
    extra = _numbers(t) - allowed_numbers
    if extra:
        probs.append(f"numbers not in the facts: {sorted(extra)}")
    pcts = {m.replace(",", ".") for m in _PCT_RE.findall(t)}
    if pcts - {pct}:
        probs.append(f"wrong percent: {sorted(pcts)} != {pct}%")
    if pct not in pcts:
        probs.append(f"effect missing: {pct}%")
    own = concepts_in(fact.text) | concepts_in(fact.name)
    if any(c.startswith("emo_") for c in own):
        own.add("emotion")  # "відео, де переважає радість" → may say "емоція радості"
    foreign = concepts_in(t) - own
    if foreign:
        probs.append(f"features not in the fact: {sorted(foreign)}")
    codes = set(_SNAKE_RE.findall(t))
    if codes:
        probs.append(f"feature codes: {sorted(codes)}")
    if known_topics:
        own_t = fact.feature[len("topic_") :].lower() if fact.feature.startswith("topic_") else ""
        low = t.lower()
        other = {x for x in known_topics if x.lower() != own_t and len(x) > 3 and x.lower() in low}
        if other:
            probs.append(f"other topics: {sorted(other)}")
    kind = fact_kind(fact)
    if kind == "strength":
        if not _KEEP_RE.search(t):
            probs.append("strength without 'keep'")
    else:
        if not (_MORE_RE if fact.direction > 0 else _LESS_RE).search(t):
            probs.append("direction word missing")
        if not _EXPERIMENT_RE.search(t):
            probs.append("not framed as an experiment")
    if _BANNED_RE.search(t):
        probs.append(f"banned wording: {_BANNED_RE.search(t).group(0)!r}")
    return probs


def _llm_items(
    facts: list[Fact], client, known_topics: set[str] | None = None
) -> tuple[list[str], list[str], list[list[str]]]:
    """Ask the LLM once, check every item; a failed item → its template.

    Returns (items, item_sources, problems). Raises ``llm.LLMError`` if the call fails.
    """
    out = client.complete_json(SYSTEM_PROMPT, "Факти:\n" + facts_json(facts))
    raw = out.get("advice", [])
    by_id: dict[int, str] = {}
    if isinstance(raw, list):
        for k, x in enumerate(raw, 1):
            if isinstance(x, dict):
                try:
                    by_id[int(x.get("id", k))] = str(x.get("text", ""))
                except (TypeError, ValueError):
                    continue
            elif isinstance(x, str):
                by_id[k] = x
    items, sources, problems = [], [], []
    for i, f in enumerate(facts, 1):
        txt = by_id.get(i, "").strip()
        p = check_item(txt, f, known_topics) if txt else ["missing in the answer"]
        if p:
            items.append(f.text)
            sources.append("template")
        else:
            items.append(txt)
            sources.append("llm")
        problems.append(p)
    return items, sources, problems


def _default_settings():
    from creator_analytics.llm import LLMSettings

    cfg_path = Path(__file__).resolve().parents[2] / "config" / "default.yaml"
    cfg = None
    if cfg_path.exists():
        import yaml

        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return LLMSettings.from_config(cfg)


# Features that are one thing for a creator: X and X_vs_creator, and these families.
SAME_THING = {
    "hashtag_uses_7d_max_log": "hashtag_uses_7d",
    "hashtag_uses_7d_mean_log": "hashtag_uses_7d",
    "has_sticker_text": "sticker",
    "sticker_len_log": "sticker",
    "has_desc": "desc",
    "desc_len_log": "desc",
    "desc_n_words": "desc",
    "sound_prev_uses_log": "sound_popularity",
    "sound_prev_authors_log": "sound_popularity",
    "sound_prev_7d_log": "sound_popularity",
    "videos_prev_1d": "posting_frequency",
    "videos_prev_7d": "posting_frequency",
}


def fact_key(feature: str) -> str:
    base = feature[: -len("_vs_creator")] if feature.endswith("_vs_creator") else feature
    return SAME_THING.get(base, base)


def collect_facts(author_id, inputs: dict, max_personal: int = 3, max_shap: int = 2) -> list[Fact]:
    """Personal checked slopes first, then SHAP facts; one fact per thing.

    ``X`` and ``X_vs_creator`` (and the families in ``SAME_THING``) describe one choice of
    the creator, so only the strongest fact about it is kept — otherwise the creator
    could get "keep your on-screen text" and "add more on-screen text" at once.
    """
    seen: set[str] = set()
    facts: list[Fact] = []
    personal = personal_facts(
        inputs.get("reliability"), author_id, 3 * max_personal, inputs.get("allowed_variants")
    )
    shap = shap_facts(inputs.get("shap_values"), inputs.get("importance"), author_id, 3 * max_shap)
    for group, cap in ((personal, max_personal), (shap, max_shap)):
        n = 0
        for f in group:
            k = fact_key(f.feature)
            if k in seen or n >= cap:
                continue
            facts.append(f)
            seen.add(k)
            n += 1
    return facts


def known_topics(inputs: dict) -> set[str]:
    names: set[str] = set()
    rel = inputs.get("reliability")
    if rel is not None and "feature" in rel.columns:
        names |= {
            f[len("topic_") :] for f in rel["feature"].unique() if str(f).startswith("topic_")
        }
    sv = inputs.get("shap_values")
    if sv is not None:
        names |= {c[len("topic_") :] for c in sv.columns if str(c).startswith("topic_")}
    return names


def build_advice(
    author_id,
    inputs: dict,
    use_llm: bool = True,
    max_personal: int = 3,
    max_shap: int = 2,
    client=None,
    settings=None,
) -> Advice:
    """Advice for one creator from checked facts.

    ``client``: an :class:`creator_analytics.llm.LLMClient` (or anything with
    ``complete_json`` and ``name``); ``None`` → built from ``settings`` (default: the
    ``llm`` section of ``config/default.yaml``). No client (provider ``templates`` or
    no API key) → template sentences.
    """
    aid = str(author_id)
    facts = collect_facts(author_id, inputs, max_personal, max_shap)
    if not facts:
        return Advice(aid, [], [NO_ADVICE], "none")
    templates = [f.text for f in facts]
    tmpl = Advice(
        aid,
        facts,
        templates,
        "templates",
        item_sources=["template"] * len(facts),
        problems=[[] for _ in facts],
    )
    if not use_llm:
        return tmpl
    if client is None:
        from creator_analytics.llm import get_client

        client = get_client(settings or _default_settings())
    if client is None:
        return tmpl
    try:
        items, sources, problems = _llm_items(facts, client, known_topics(inputs))
    except Exception as e:  # network / quota / bad JSON → templates for all items
        tmpl.note = f"LLM skipped: {type(e).__name__}: {e}"[:300]
        tmpl.model = getattr(client, "name", "")
        return tmpl
    n_llm = sources.count("llm")
    source = "llm" if n_llm == len(facts) else ("mixed" if n_llm else "templates")
    note = "" if n_llm == len(facts) else f"{len(facts) - n_llm} item(s) replaced by templates"
    return Advice(aid, facts, items, source, note, sources, problems, getattr(client, "name", ""))


# ------------------------------------------------------------------ #
# Pre-generated examples (results/advice_examples.json)               #
# ------------------------------------------------------------------ #
EXAMPLES_FILE = "advice_examples.json"


def advice_to_dict(a: Advice) -> dict:
    return {
        "author_id": a.author_id,
        "source": a.source,
        "model": a.model,
        "note": a.note,
        "items": [
            {
                "text": txt,
                "source": a.item_sources[i] if i < len(a.item_sources) else "template",
                "rejected_llm_because": (a.problems[i] if i < len(a.problems) else []),
                "fact": fact_payload(a.facts[i], i + 1) | {"feature_code": a.facts[i].feature},
            }
            for i, txt in enumerate(a.items)
            if i < len(a.facts)
        ]
        or [{"text": a.items[0], "source": "none", "rejected_llm_because": [], "fact": None}],
    }


def examples_document(advices: list[Advice], meta: dict) -> dict:
    counts: dict[str, int] = {}
    for a in advices:
        counts[a.source] = counts.get(a.source, 0) + 1
    n_items = sum(len(a.facts) for a in advices)
    n_llm = sum(a.item_sources.count("llm") for a in advices)
    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_creators": len(advices),
            "creators_by_source": counts,
            "items_total": n_items,
            "items_from_llm": n_llm,
            "items_from_templates": n_items - n_llm,
        }
        | meta,
        "creators": [advice_to_dict(a) for a in advices],
    }


def load_advice_examples(path: str | Path = Path("results") / EXAMPLES_FILE) -> dict | None:
    """``results/advice_examples.json`` as a dict keyed by author_id (None if absent)."""
    p = Path(path)
    if not p.exists():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    return {
        "meta": doc.get("meta", {}),
        "by_author": {str(c["author_id"]): c for c in doc["creators"]},
    }
