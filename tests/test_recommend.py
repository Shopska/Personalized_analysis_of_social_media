"""Tests for the fact-based advice (recommend.build_advice)."""

import numpy as np
import pandas as pd

from creator_analytics import recommend as rec


def _inputs():
    reliability = pd.DataFrame(
        {
            "variant": ["+trends", "+trends", "+hooks", "+trends"],
            "author_id": [7, 7, 7, 8],
            "coef": [0.2, -0.05, 0.1, 0.3],
            "p_value": [0.05, 0.05, 0.05, 0.4],
            "reliable": [True, True, False, False],
            "feature": [
                "hashtag_d1_med_log",
                "sound_d1_med_log",
                "hook_p_question",
                "hashtag_d1_med_log",
            ],
            "n_train": [80, 80, 80, 50],
        }
    )
    rng = np.random.default_rng(0)
    n = 12
    shap_values = pd.DataFrame(
        {
            "video_id": np.arange(2 * n),
            "author_id": [7] * n + [9] * n,
            "y": rng.normal(size=2 * n),
            "pred": rng.normal(size=2 * n),
            "duration_log": [-0.1] * n + [0.08] * n,  # 7: costs, 9: strength
            "followers_log": [0.5] * 2 * n,  # not actionable
            "n_hashtags": [0.001] * 2 * n,  # too small
        }
    )
    importance = pd.DataFrame(
        {
            "feature": ["followers_log", "duration_log", "n_hashtags"],
            "mean_abs_shap": [0.5, 0.09, 0.001],
            "direction": [0.9, 0.6, 0.5],
        }
    )
    return {"reliability": reliability, "shap_values": shap_values, "importance": importance}


def test_only_reliable_actionable_slopes_and_shap_gaps(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    a = rec.build_advice(7, _inputs())
    assert a.source == "templates"
    feats = [f.feature for f in a.facts]
    assert feats == ["hashtag_d1_med_log", "sound_d1_med_log", "duration_log"]
    assert a.facts[0].direction == 1 and a.facts[0].effect_pct == 22  # exp(0.2) - 1
    assert a.facts[1].direction == -1 and "рідше" in a.items[1]
    assert a.facts[2].detail["kind"] == "gap" and "більше" in a.items[2]
    assert len(a.items) == len(a.facts)


def test_strength_and_no_advice(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    b = rec.build_advice(9, _inputs())
    assert [f.detail["kind"] for f in b.facts] == ["strength"]
    c = rec.build_advice(8, _inputs())  # slope not reliable, no SHAP rows
    assert c.source == "none" and c.facts == [] and c.items == [rec.NO_ADVICE]


class FakeClient:
    """Stands in for llm.LLMClient: returns a fixed JSON answer."""

    name = "fake:model"

    def __init__(self, answer=None, exc=None):
        self.answer, self.exc, self.calls = answer, exc, []

    def complete_json(self, system, user):
        self.calls.append((system, user))
        if self.exc:
            raise self.exc
        return self.answer


def _good_items(facts):
    out = []
    for i, f in enumerate(facts, 1):
        if f.detail.get("kind") == "strength":
            t = f"Твоя сильна сторона, ~{f.effect_pct}%: варто зберегти."
        else:
            w = "частіше" if f.direction > 0 else "рідше"
            t = f"Експеримент: спробуй {w} — у середньому ~{f.effect_pct}% різниці."
        out.append({"id": i, "text": t})
    return {"advice": out}


def test_llm_items_accepted_and_bad_item_falls_back():
    inp = _inputs()
    facts = rec.collect_facts(7, inp)
    ans = _good_items(facts)
    ans["advice"][0]["text"] = "Експеримент: спробуй частіше — це дасть +99% переглядів."
    a = rec.build_advice(7, inp, client=FakeClient(ans))
    assert a.source == "mixed" and a.model == "fake:model"
    assert a.item_sources == ["template", "llm", "llm"]
    assert a.items[0] == facts[0].text  # replaced by the template
    assert any("numbers" in p for p in a.problems[0])
    # the LLM got the facts as JSON, nothing else
    payload = FakeClient(_good_items(facts))
    rec.build_advice(7, inp, client=payload)
    sent = payload.calls[0][1]
    assert '"effect_pct": 22' in sent and "followers" not in sent


def test_llm_failure_or_no_client_gives_templates(monkeypatch):
    from creator_analytics.llm import LLMError

    a = rec.build_advice(7, _inputs(), client=FakeClient(exc=LLMError("HTTP 429")))
    assert a.source == "templates" and "429" in a.note
    assert a.items == [f.text for f in a.facts]
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert rec.build_advice(7, _inputs()).source == "templates"  # no key → templates


def test_only_groups_that_passed_step8(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    inp = _inputs() | {"allowed_variants": {"+hooks"}}
    a = rec.build_advice(7, inp)
    assert [f.source for f in a.facts] == ["shap"]


def test_names_and_actionable():
    assert rec.is_actionable("duration_log_vs_creator") and rec.is_actionable("topic_Lifestyle")
    assert not rec.is_actionable("followers_log") and not rec.is_actionable("form_slope10")
    assert rec.feature_name_uk("duration_log_vs_creator") == rec.feature_name_uk("duration_log")


def test_one_fact_per_thing():
    inp = _inputs()
    inp["reliability"] = pd.DataFrame(
        {
            "variant": ["+trends", "+trends"],
            "author_id": [5, 5],
            "coef": [0.2, 0.1],
            "p_value": [0.05, 0.05],
            "reliable": [True, True],
            "feature": ["hashtag_uses_7d_max_log", "hashtag_uses_7d_mean_log"],
            "n_train": [80, 80],
        }
    )
    n = 12
    inp["shap_values"] = pd.DataFrame(
        {
            "author_id": [5] * n,
            "sticker_len_log": [-0.05] * n,  # gap
            "sticker_len_log_vs_creator": [0.04] * n,  # strength of the same thing
        }
    )
    inp["importance"] = pd.DataFrame(
        {
            "feature": ["sticker_len_log", "sticker_len_log_vs_creator"],
            "mean_abs_shap": [0.05, 0.04],
            "direction": [0.8, 0.9],
        }
    )
    feats = [f.feature for f in rec.collect_facts(5, inp)]
    assert feats == ["hashtag_uses_7d_max_log", "sticker_len_log"]
