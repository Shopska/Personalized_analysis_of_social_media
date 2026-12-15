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

Each fact carries its numbers and a template sentence. The LLM (optional, Claude Haiku,
``ANTHROPIC_API_KEY``) only rephrases the given facts: it gets no other data, and an
answer that changes the number of items or brings in numbers that are not in the facts
is rejected in favour of the templates. Without a key the templates are used.

Public API:
    load_advice_inputs(results_dir)        -> dict of the frames above (missing → None)
    personal_facts(reliability, author_id)  -> list[Fact]
    shap_facts(shap_values, importance, author_id) -> list[Fact]
    build_advice(author_id, inputs, use_llm=True) -> Advice

The older ``build_shap_context`` / ``get_recommendations`` (SHAP of the random-split
model) are kept below for the current Streamlit demo.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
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
    "desc_len_log": "довжини опису",
    "desc_n_words": "слів в описі",
    "desc_n_emojis": "емодзі в описі",
    "desc_n_mentions": "@-згадок в описі",
    "desc_has_question": "питань в описі",
    "n_hashtags": "хештегів",
    "has_sticker_text": "тексту на екрані",
    "sticker_len_log": "тексту на екрані (довжина)",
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
        name = FEATURE_UK[base]
        return f"{name} (порівняно з твоїм звичним)" if base != feature else name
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
    items: list[str]  # what to show
    source: str  # "llm" | "templates" | "none"
    note: str = ""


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
                f"{'більше' if d > 0 else 'менше'} переглядів, ніж інші твої відео. Спробуй "
                f"{'частіше' if d > 0 else 'рідше'} — це закономірність, а не гарантія."
            )
        else:
            text = (
                f"У твоїх власних відео: коли у відео більше {name}, ніж зазвичай у тебе, "
                f"перегляди в середньому на ~{pct}% {'вищі' if d > 0 else 'нижчі'}. Спробуй "
                f"{'частіше' if d > 0 else 'рідше'} — це закономірність твоєї історії, "
                "а не гарантія."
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
                    f"твоїх відео на ~{pct}%. Можна спробувати {'частіше' if d > 0 else 'рідше'}."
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
                f"середньому знижує прогноз для них на ~{pct}%. Можна спробувати "
                f"{'більше' if more else 'менше'} {name}."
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


_SYSTEM_PROMPT_FACTS = """\
Ти допомагаєш TikTok-креатору зрозуміти результати аналізу його відео.
Тобі дають перелік перевірених фактів. Перепиши КОЖЕН факт як одну коротку пораду \
(1–2 речення) українською, на «ти».
Правила:
1. Не додавай нових фактів, причин, цифр чи порад, яких немає у фактах.
2. Збережи всі числа (відсотки) і напрям (більше / менше) точно як у факті.
3. Пиши «пов'язано з», «у середньому», а не «призводить до» чи «гарантує».
4. Без кліше про «автентичність», «регулярність», «якісний контент».
Відповідай лише JSON-масивом рядків, по одному на факт, у тому ж порядку."""


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", text))


def _llm_rephrase(facts: list[Fact], model: str | None = None) -> list[str]:
    import anthropic

    client = anthropic.Anthropic()
    msg = "\n".join(f"{i}. {f.text}" for i, f in enumerate(facts, 1))
    resp = client.messages.create(
        model=model or os.environ.get("RECOMMEND_MODEL", "claude-haiku-4-5-20251001"),
        max_tokens=800,
        system=_SYSTEM_PROMPT_FACTS,
        messages=[{"role": "user", "content": "Факти:\n" + msg}],
    )
    text = resp.content[0].text.strip()
    text = text[text.find("[") : text.rfind("]") + 1]
    items = [str(x).strip() for x in json.loads(text)]
    if len(items) != len(facts):
        raise ValueError("LLM changed the number of items")
    allowed = set().union(*(_numbers(f.text) for f in facts))
    if any(not _numbers(it) <= allowed for it in items):
        raise ValueError("LLM added numbers that are not in the facts")
    return items


NO_ADVICE = (
    "Для цього креатора немає порад, які пройшли перевірку надійності: на його відео "
    "жодна ознака не пов'язана з переглядами сильніше, ніж у перемішаних даних. "
    "Чесніше нічого не радити, ніж радити навмання."
)


def build_advice(
    author_id,
    inputs: dict,
    use_llm: bool = True,
    max_personal: int = 3,
    max_shap: int = 2,
) -> Advice:
    """Personal checked slopes first, then SHAP facts (no duplicate features)."""
    facts = personal_facts(
        inputs.get("reliability"), author_id, max_personal, inputs.get("allowed_variants")
    )
    seen = {f.feature for f in facts}
    for f in shap_facts(inputs.get("shap_values"), inputs.get("importance"), author_id, max_shap):
        if f.feature not in seen:
            facts.append(f)
            seen.add(f.feature)
    if not facts:
        return Advice(str(author_id), [], [NO_ADVICE], "none")
    if use_llm and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return Advice(str(author_id), facts, _llm_rephrase(facts), "llm")
        except Exception as e:  # any API / parsing / check failure → templates
            return Advice(
                str(author_id),
                facts,
                [f.text for f in facts],
                "templates",
                note=f"LLM skipped: {type(e).__name__}: {e}",
            )
    return Advice(str(author_id), facts, [f.text for f in facts], "templates")
