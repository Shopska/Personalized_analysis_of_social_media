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


def test_llm_output_with_new_numbers_falls_back(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")

    def fake(facts, model=None):
        items = ["порада 99%"] * len(facts)
        allowed = set().union(*(rec._numbers(f.text) for f in facts))
        if any(not rec._numbers(i) <= allowed for i in items):
            raise ValueError("LLM added numbers that are not in the facts")
        return items

    monkeypatch.setattr(rec, "_llm_rephrase", fake)
    a = rec.build_advice(7, _inputs())
    assert a.source == "templates" and "numbers" in a.note
    monkeypatch.setattr(
        rec, "_llm_rephrase", lambda facts, model=None: [f"ok {i}" for i in range(len(facts))]
    )
    assert rec.build_advice(7, _inputs()).source == "llm"


def test_only_groups_that_passed_step8(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    inp = _inputs() | {"allowed_variants": {"+hooks"}}
    a = rec.build_advice(7, inp)
    assert [f.source for f in a.facts] == ["shap"]


def test_names_and_actionable():
    assert rec.is_actionable("duration_log_vs_creator") and rec.is_actionable("topic_Lifestyle")
    assert not rec.is_actionable("followers_log") and not rec.is_actionable("form_slope10")
    assert "звичним" in rec.feature_name_uk("duration_log_vs_creator")
