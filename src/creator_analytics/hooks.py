"""Plan step 6, group ``hooks``: what kind of opening ("hook") a video uses.

The hook text is the first ``n_words`` words of the transcript plus the first
``n_words`` words of the on-screen text (``sticker_text``). A zero-shot NLI model
sorts it into a few coarse categories a creator can act on:

- ``question``       – opens with a question to the viewer;
- ``bold_claim``     – opens with a bold or surprising claim;
- ``story``          – starts telling a personal story;
- ``direct_address`` – talks straight to the viewer (instruction, call to action).

The classifier is pretrained and never sees our targets; every video is classified from
its own content only, which is known at publish time. So the group learns nothing from
our data and needs no refitting inside a CV fold. Labelling ~200k videos needs a GPU,
so it runs once (``scripts/label_hooks.py``, notebook 13) and is cached in
``hooks.labels_path``; :func:`add_hook_features` only reads that cache.

Features: ``hook_p_<category>`` (class probabilities; all 0 when the video has neither
a transcript nor on-screen text).

Human check: :func:`review_sample` draws a stratified sample (default 250) with an empty
``human_label`` column; :func:`export_for_review` writes 30–50 of them to a CSV for
manual checking, and :func:`review_agreement` scores the filled-in file.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

GROUP = "hooks"
CATEGORIES = ["question", "bold_claim", "story", "direct_address"]
NONE = "none"  # no hook text at all
# NLI hypotheses: "The opening of this video {description}."
DESCRIPTIONS = {
    "question": "asks the viewer a question",
    "bold_claim": "makes a bold or surprising claim",
    "story": "starts telling a personal story",
    "direct_address": "tells the viewer directly what to do",
}
HYPOTHESIS_TEMPLATE = "The opening of this video {}."
DEFAULT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
# a label "needs review" when the model is unsure: low top probability or a close second
REVIEW_MIN_CONFIDENCE = 0.5
REVIEW_MIN_MARGIN = 0.15


def feature_names(categories=CATEGORIES) -> list[str]:
    return [f"hook_p_{c}" for c in categories]


# ── Hook text ─────────────────────────────────────────────────────────────────


def _first_words(text, n: int) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    words = str(text).split()
    return " ".join(words[:n])


def hook_text(transcript, sticker_text, n_words: int = 15) -> str:
    """First ``n_words`` of the transcript, then (``" | "``) the first ``n_words`` of the
    on-screen text. Empty string when both are missing."""
    parts = [_first_words(transcript, n_words), _first_words(sticker_text, n_words)]
    return " | ".join(p for p in parts if p)


def hook_texts(videos: pd.DataFrame, n_words: int = 15) -> pd.Series:
    tr = videos["transcript"] if "transcript" in videos else pd.Series(None, index=videos.index)
    st = videos["sticker_text"] if "sticker_text" in videos else pd.Series(None, index=videos.index)
    return pd.Series(
        [hook_text(a, b, n_words) for a, b in zip(tr, st)], index=videos.index, dtype=object
    )


# ── Classifiers ───────────────────────────────────────────────────────────────

_RULES = {
    "question": [r"\?", r"^(what|why|how|who|did|do|does|is|are|can|would|have)\b"],
    "bold_claim": [
        r"\b(best|worst|never|nobody|no one|everyone|always|secret|truth|biggest|only)\b",
        r"\b\d+\s?%",
        r"!",
    ],
    "story": [
        r"\b(i|my|me|we)\b.*\b(was|were|went|had|got|did|told|decided)\b",
        r"\b(story ?time|yesterday|last (week|night|year)|one day|when i)\b",
    ],
    "direct_address": [
        r"\b(you|your|you're|y'all)\b",
        r"^(stop|watch|try|follow|save|wait|look|don't|do not)\b",
        r"\b(follow|comment|like|share|save) (for|this|if)\b",
    ],
}


def classify_rules(texts: list[str], categories=CATEGORIES) -> pd.DataFrame:
    """Keyword baseline (English only); used in tests and as an offline fallback.

    Each matching pattern adds 1 to its category, plus a 0.25 prior for every category;
    the scores are normalised to probabilities.
    """
    rows = []
    for t in texts:
        s = t.lower().strip()
        scores = np.array(
            [0.25 + sum(bool(re.search(p, s)) for p in _RULES.get(c, [])) for c in categories],
            dtype=float,
        )
        rows.append(scores / scores.sum())
    return pd.DataFrame(rows, columns=list(categories), dtype=float)


_PIPELINES: dict = {}


def classify_zero_shot(
    texts: list[str],
    categories=CATEGORIES,
    model: str = DEFAULT_MODEL,
    batch_size: int = 64,
    device: int | str | None = None,
    descriptions: dict | None = None,
    hypothesis_template: str = HYPOTHESIS_TEMPLATE,
) -> pd.DataFrame:
    """Zero-shot NLI probabilities (``transformers`` pipeline, single-label softmax)."""
    from transformers import pipeline  # imported here: only labelling needs it

    if device is None:
        try:
            import torch

            device = 0 if torch.cuda.is_available() else -1
        except ImportError:
            device = -1
    desc = {**DESCRIPTIONS, **(descriptions or {})}
    labels = [desc[c] for c in categories]
    key = (model, str(device))
    if key not in _PIPELINES:  # load the model once per process (chunked labelling)
        _PIPELINES[key] = pipeline("zero-shot-classification", model=model, device=device)
    clf = _PIPELINES[key]
    out = clf(
        list(texts),
        candidate_labels=labels,
        hypothesis_template=hypothesis_template,
        multi_label=False,
        batch_size=batch_size,
        truncation=True,
    )
    if isinstance(out, dict):
        out = [out]
    back = {d: c for c, d in zip(categories, labels)}
    rows = [{back[lab]: s for lab, s in zip(o["labels"], o["scores"])} for o in out]
    return pd.DataFrame(rows, columns=list(categories), dtype=float)


def summarise_probs(probs: pd.DataFrame, has_text: np.ndarray) -> pd.DataFrame:
    """Category (argmax, ``none`` without text), confidence and top-2 margin."""
    p = probs.to_numpy()
    top2 = -np.sort(-p, axis=1)[:, :2] if p.shape[1] > 1 else np.c_[p, np.zeros(len(p))]
    out = pd.DataFrame(index=probs.index)
    out["hook_category"] = np.where(has_text, probs.idxmax(axis=1), NONE)
    out["hook_confidence"] = np.where(has_text, top2[:, 0], np.nan)
    out["hook_margin"] = np.where(has_text, top2[:, 0] - top2[:, 1], np.nan)
    out["needs_review"] = has_text & (
        (out["hook_confidence"] < REVIEW_MIN_CONFIDENCE) | (out["hook_margin"] < REVIEW_MIN_MARGIN)
    )
    return out


def label_hooks(
    videos: pd.DataFrame,
    backend: str = "zero_shot",
    categories=CATEGORIES,
    n_words: int = 15,
    cache_path: str | Path | None = None,
    chunk_size: int = 20_000,
    **classifier_kwargs,
) -> pd.DataFrame:
    """Classify the hook of every video; returns one row per ``video_id`` of ``videos``.

    Identical hook texts are classified once. With ``cache_path``, videos already in the
    cache (same backend and model) are not classified again, and the cache is written
    after every ``chunk_size`` new texts, so an interrupted run resumes where it stopped.
    Other videos in the cache are kept.
    """
    cats = list(categories)
    model = classifier_kwargs.get("model", DEFAULT_MODEL) if backend == "zero_shot" else "rules"
    if backend not in ("zero_shot", "rules"):
        raise ValueError(f"hooks.backend must be 'zero_shot' or 'rules', got {backend!r}")
    vids = videos.drop_duplicates("video_id")
    todo = pd.DataFrame(
        {"video_id": vids["video_id"].to_numpy(), "hook_text": hook_texts(vids, n_words).to_numpy()}
    )
    cache = None
    if cache_path is not None and Path(cache_path).exists():
        cache = pd.read_parquet(cache_path)
        same = cache["model"].eq(model) & cache["backend"].eq(backend)
        todo = todo[~todo["video_id"].isin(cache.loc[same, "video_id"])]

    def classify(texts: list[str]) -> pd.DataFrame:
        if backend == "zero_shot":
            return classify_zero_shot(texts, cats, **classifier_kwargs)
        return classify_rules(texts, cats)

    uniq = [t for t in todo["hook_text"].unique() if t]
    chunks = [uniq[i : i + chunk_size] for i in range(0, len(uniq), chunk_size)] or [[]]
    done_texts: set[str] = set()
    for k, chunk in enumerate(chunks):
        probs = classify(chunk).set_axis(chunk) if chunk else pd.DataFrame(columns=cats)
        done_texts |= set(chunk)
        # rows whose text is now classified (empty texts go with the last chunk)
        last = k == len(chunks) - 1
        part = todo[todo["hook_text"].isin(done_texts) | (last & todo["hook_text"].eq(""))]
        todo = todo.drop(part.index)
        p = probs.astype(float).reindex(part["hook_text"]).fillna(0.0).set_axis(part.index)
        has_text = part["hook_text"].ne("").to_numpy()
        new = pd.concat([part, p.add_prefix("p_"), summarise_probs(p, has_text)], axis=1)
        new = new.assign(backend=backend, model=model, n_words=n_words)
        if cache is None or cache.empty:
            cache = new.reset_index(drop=True)
        else:
            keep = cache[~cache["video_id"].isin(new["video_id"])]
            cache = pd.concat([keep, new], ignore_index=True)
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            cache.to_parquet(cache_path, index=False)
        if len(chunks) > 1:
            logger.info("hooks: chunk %d/%d done (%d texts)", k + 1, len(chunks), len(chunk))
        done_texts.clear()
    same = cache["model"].eq(model) & cache["backend"].eq(backend)
    out = cache[same & cache["video_id"].isin(vids["video_id"])]
    return out.drop_duplicates("video_id", keep="last").reset_index(drop=True)


# ── Features ──────────────────────────────────────────────────────────────────


def load_labels(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Label the hooks first: `python scripts/label_hooks.py` "
            "(needs a GPU; see notebook 13), or set new_groups.hooks.enabled: false."
        )
    return pd.read_parquet(path)


def add_hook_features(
    df: pd.DataFrame, labels: pd.DataFrame, categories=CATEGORIES
) -> tuple[pd.DataFrame, list[str]]:
    """Add ``hook_p_<category>`` (and the helper column ``hook_category``) from labels."""
    out = df.copy()
    lab = labels.drop_duplicates("video_id", keep="last").set_index("video_id")
    names = feature_names(categories)
    for c, name in zip(categories, names):
        out[name] = out["video_id"].map(lab[f"p_{c}"]).astype(float)
    out["hook_category"] = out["video_id"].map(lab["hook_category"])
    return out, names


# ── Human review ──────────────────────────────────────────────────────────────

REVIEW_COLUMNS = [
    "video_id",
    "hook_text",
    "hook_category",
    "hook_confidence",
    "hook_margin",
    "needs_review",
    "human_label",
    "comment",
]


def review_sample(
    labels: pd.DataFrame, n: int = 250, seed: int = 42, categories=CATEGORIES
) -> pd.DataFrame:
    """Stratified sample of labelled videos with text: about ``n / len(categories)`` per
    predicted category (topped up from the rest if a category is small), with empty
    ``human_label`` / ``comment`` columns to fill in."""
    pool = labels[labels["hook_category"].ne(NONE)].drop_duplicates("video_id")
    rng = np.random.default_rng(seed)
    per = n // len(categories)
    picked = []
    for c in categories:
        g = pool[pool["hook_category"].eq(c)]
        picked.append(g.sample(min(per, len(g)), random_state=int(rng.integers(1 << 31))))
    sample = pd.concat(picked)
    rest = pool[~pool["video_id"].isin(sample["video_id"])]
    if len(sample) < n and len(rest):
        top_up = rest.sample(min(n - len(sample), len(rest)), random_state=seed)
        sample = pd.concat([sample, top_up])
    sample = sample.assign(human_label="", comment="")
    sample = sample.sort_values(["hook_category", "hook_confidence"])
    return sample[REVIEW_COLUMNS].reset_index(drop=True)


def export_for_review(
    sample: pd.DataFrame,
    path: str | Path,
    n: int = 40,
    seed: int = 42,
    categories=CATEGORIES,
) -> pd.DataFrame:
    """Write ``n`` (30–50) rows of ``sample`` to a CSV for manual checking.

    Equal share per predicted category; within a category, the uncertain labels
    (``needs_review``) come first, so the human check covers the risky cases.
    """
    if not 1 <= n <= len(sample):
        raise ValueError(f"n must be between 1 and {len(sample)}, got {n}")
    rng = np.random.default_rng(seed)
    shuffled = sample.assign(_r=rng.random(len(sample)))
    shuffled = shuffled.sort_values(["needs_review", "_r"], ascending=[False, True])
    per = int(np.ceil(n / len(categories)))
    out = shuffled.groupby("hook_category", group_keys=False).head(per)
    if len(out) < n:
        out = pd.concat([out, shuffled[~shuffled.index.isin(out.index)].head(n - len(out))])
    out = out.head(n).drop(columns="_r").sort_values(["hook_category", "video_id"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out.reset_index(drop=True)


def review_agreement(reviewed: pd.DataFrame, categories=CATEGORIES) -> dict:
    """Agreement of the model with the filled-in ``human_label`` column."""
    done = reviewed[reviewed["human_label"].fillna("").astype(str).str.strip().ne("")]
    if done.empty:
        return {"n_reviewed": 0}
    human = done["human_label"].astype(str).str.strip()
    pred = done["hook_category"].astype(str)
    labels = list(categories) + [NONE, "other"]
    conf = pd.crosstab(pred.rename("model"), human.rename("human")).reindex(
        index=[c for c in labels if c in set(pred)],
        columns=[c for c in labels if c in set(human)] + sorted(set(human) - set(labels)),
        fill_value=0,
    )
    acc = float((human == pred).mean())
    per_cat = {c: float((human[pred == c] == c).mean()) for c in categories if (pred == c).any()}
    return {
        "n_reviewed": int(len(done)),
        "accuracy": acc,
        "precision_per_category": per_cat,
        "confusion": conf,
    }
