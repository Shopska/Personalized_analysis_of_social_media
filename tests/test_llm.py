"""LLM layer: provider switch, HTTP payloads (mocked), answer checker, examples file."""

import io
import json
import urllib.error

import pytest

from creator_analytics import llm
from creator_analytics import recommend as rec


def _fact(direction=1, pct=12, kind=None, feature="hashtag_uses_7d_mean_log", source="personal"):
    name = rec.feature_name_uk(feature)
    f = rec.Fact(source, feature, name, direction, pct, "", {"n_train": 80, "p_value": 0.05})
    if source == "shap":
        f.detail = {"kind": kind or "gap", "n_videos": 30}
        if kind == "strength":
            f.text = (
                f"Сильна сторона: твій звичний рівень {name} підвищує прогноз на ~{pct}% "
                "— варто зберегти."
            )
            return f
    w = "частіше" if direction > 0 else "рідше"
    f.text = f"Коли у відео більше {name}, перегляди на ~{pct}% вищі. Експеримент: спробуй {w}."
    return f


# ---------------- checker ----------------
def test_template_passes_and_good_rephrase_passes():
    f = _fact()
    assert rec.check_item(f.text, f) == []
    ok = "Експеримент: на кількох наступних відео додавай більше популярних хештегів (~12%)."
    assert rec.check_item(ok, f) == []
    assert rec.check_item("У 80 твоїх відео: спробуй частіше популярні хештеги, ~12%.", f) == []


@pytest.mark.parametrize(
    "text,reason",
    [
        ("Експеримент: спробуй частіше хештеги — ~15%.", "wrong percent"),
        ("Експеримент: спробуй частіше хештеги.", "missing"),
        ("Експеримент: спробуй частіше хештеги (~12%) і публікуй о 18:00.", "numbers"),
        (
            "Експеримент: спробуй частіше хештеги (~12%) і трендові звуки.",
            "features not in the fact",
        ),
        ("Експеримент: більше hashtag_uses_7d_mean_log (~12%).", "feature codes"),
        ("Експеримент: спробуй рідше хештеги (~12%).", "direction"),
        ("Додай більше хештегів (~12%).", "experiment"),
        ("Експеримент: більше хештегів (~12%) гарантує ріст.", "banned"),
        ("", "empty"),
    ],
)
def test_checker_rejects(text, reason):
    probs = rec.check_item(text, _fact())
    assert probs and any(reason in p for p in probs), probs


def test_checker_emotions_and_strength():
    joy = _fact(direction=-1, pct=3, feature="dominant_emotion_joy")
    joy.text = "Відео, де переважає радість, набирають на ~3% менше. Експеримент: спробуй рідше."
    assert rec.check_item("Експеримент: рідше радісних відео — ~3% менше переглядів.", joy) == []
    assert rec.check_item("Експеримент: рідше емоції радості, ~3%.", joy) == []
    bad = rec.check_item("Експеримент: рідше радості, більше страху — ~3%.", joy)
    assert any("emo_fear" in p for p in bad)
    s = _fact(kind="strength", source="shap", feature="duration_log", pct=4)
    assert rec.check_item("Тривалість твоїх відео — сильна сторона (~4%), тримай її.", s) == []
    assert any("keep" in p for p in rec.check_item("Тривалість відео дає ~4%.", s))


def test_checker_other_topic():
    f = _fact(feature="topic_Food", pct=6)
    f.text = "Відео на тему «Food» набирають на ~6% більше. Експеримент: спробуй частіше."
    assert (
        rec.check_item("Експеримент: частіше відео на тему «Food» (~6%).", f, {"Food", "Travel"})
        == []
    )
    p = rec.check_item("Експеримент: частіше відео на тему «Travel» (~6%).", f, {"Food", "Travel"})
    assert any("other topics" in x for x in p)


# ---------------- provider switch ----------------
def test_settings_from_config_and_override(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    cfg = {"llm": {"provider": "groq", "models": {"groq": "m1"}, "temperature": 0}}
    s = llm.LLMSettings.from_config(cfg)
    assert (s.provider, s.model, s.temperature) == ("groq", "m1", 0.0)
    assert llm.LLMSettings.from_config(cfg, "gemini").model == llm.DEFAULT_MODELS["gemini"]
    monkeypatch.setenv("LLM_PROVIDER", "templates")
    assert llm.get_client(llm.LLMSettings.from_config(cfg)) is None
    monkeypatch.delenv("LLM_PROVIDER")
    with pytest.raises(ValueError):
        llm.LLMSettings.from_config({"llm": {"provider": "gpt"}})


def test_no_key_no_client(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm.get_client(llm.LLMSettings(provider="groq", model="m")) is None
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert llm.get_client(llm.LLMSettings(provider="groq", model="m")).name == "groq:m"


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_urlopen(captured, body):
    def f(req, timeout=None):
        captured.append(req)
        return _Resp(json.dumps(body).encode())

    return f


def test_gemini_and_groq_requests(monkeypatch):
    cap = []
    answer = '{"advice": [{"id": 1, "text": "x"}]}'
    monkeypatch.setattr(
        llm.urllib.request,
        "urlopen",
        _fake_urlopen(cap, {"candidates": [{"content": {"parts": [{"text": answer}]}}]}),
    )
    c = llm.LLMClient(llm.LLMSettings(provider="gemini", model="gm"), "KEY")
    assert c.complete_json("sys", "user") == {"advice": [{"id": 1, "text": "x"}]}
    req = cap[-1]
    assert "models/gm:generateContent" in req.full_url and req.get_header("X-goog-api-key") == "KEY"
    sent = json.loads(req.data)
    assert sent["systemInstruction"]["parts"][0]["text"] == "sys"
    assert sent["generationConfig"]["responseMimeType"] == "application/json"

    monkeypatch.setattr(
        llm.urllib.request,
        "urlopen",
        _fake_urlopen(cap, {"choices": [{"message": {"content": "```json\n" + answer + "\n```"}}]}),
    )
    c = llm.LLMClient(llm.LLMSettings(provider="groq", model="lm"), "KEY")
    assert c.complete_json("sys", "user")["advice"][0]["text"] == "x"
    sent = json.loads(cap[-1].data)
    assert sent["model"] == "lm" and sent["response_format"] == {"type": "json_object"}
    assert cap[-1].get_header("Authorization") == "Bearer KEY"


def test_parse_json_with_thinking_text_and_cut_off():
    t = 'Plan: answer as {"advice": [...]}.\n```json\n{"advice": [{"id": 1, "text": "a"}]}\n```'
    assert llm._parse_json(t) == {"advice": [{"id": 1, "text": "a"}]}
    with pytest.raises(llm.LLMError, match="cut off"):
        llm._parse_json('{\n "advice": [\n  {"id": 1, "text": "Експери')


def test_gemini_skips_thought_parts_and_reports_max_tokens(monkeypatch):
    cap = []
    body = {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"text": "thinking {not json", "thought": True},
                        {"text": '{"advice": []}'},
                    ]
                },
            }
        ]
    }
    monkeypatch.setattr(llm.urllib.request, "urlopen", _fake_urlopen(cap, body))
    c = llm.LLMClient(llm.LLMSettings(provider="gemini", model="gm"), "K")
    assert c.complete_json("s", "u") == {"advice": []}
    body["candidates"][0] = {
        "finishReason": "MAX_TOKENS",
        "content": {"parts": [{"text": '{"adv'}]},
    }
    monkeypatch.setattr(llm.urllib.request, "urlopen", _fake_urlopen(cap, body))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(llm.LLMError, match="max_tokens"):
        c.complete_json("s", "u")


def test_retry_on_429_then_error(monkeypatch):
    calls = []

    def f(req, timeout=None):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 429, "quota", {}, io.BytesIO(b"quota"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", f)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    c = llm.LLMClient(llm.LLMSettings(provider="groq", model="m", max_retries=2), "k")
    with pytest.raises(llm.LLMError, match="429"):
        c.complete_json("s", "u")
    assert len(calls) == 3


def test_examples_roundtrip(tmp_path):
    f = _fact()
    a = rec.Advice("42", [f], ["x"], "llm", item_sources=["llm"], problems=[[]], model="g:m")
    none = rec.Advice("43", [], [rec.NO_ADVICE], "none")
    doc = rec.examples_document([a, none], {"provider": "gemini"})
    assert doc["meta"]["items_from_llm"] == 1 and doc["meta"]["creators_by_source"] == {
        "llm": 1,
        "none": 1,
    }
    p = tmp_path / "ex.json"
    p.write_text(json.dumps(doc, ensure_ascii=False))
    ex = rec.load_advice_examples(p)
    assert ex["by_author"]["42"]["items"][0]["fact"]["effect_pct"] == 12
    assert ex["by_author"]["43"]["items"][0]["text"] == rec.NO_ADVICE
    assert rec.load_advice_examples(tmp_path / "missing.json") is None


def test_chain_falls_back_and_skips_failed_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.setenv("GROQ_API_KEY", "q")
    s = llm.LLMSettings.from_config({"llm": {"provider": "gemini", "fallback": ["groq"]}})
    chain = llm.get_client(s)
    assert [c.s.provider for c in chain.clients] == ["gemini", "groq"]
    calls = []

    def fake(self, system, user):
        calls.append(self.s.provider)
        if self.s.provider == "gemini":
            raise llm.LLMError("HTTP 429")
        return {"advice": []}

    monkeypatch.setattr(llm.LLMClient, "complete_json", fake)
    assert chain.complete_json("s", "u") == {"advice": []} and chain.name.startswith("groq")
    chain.complete_json("s", "u")  # gemini on cooldown → straight to groq
    assert calls == ["gemini", "groq", "groq"]
    monkeypatch.delenv("GROQ_API_KEY")
    assert isinstance(llm.get_client(s), llm.LLMClient)  # no fallback key → single client
