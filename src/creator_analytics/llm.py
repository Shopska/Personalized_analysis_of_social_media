"""LLM providers for the advice layer, switchable with one line in the config.

``config/default.yaml``::

    llm:
      provider: gemini        # gemini | groq | anthropic | templates

``templates`` (or a provider without its API key) means no LLM at all: the advice is
the template sentences from :mod:`creator_analytics.recommend`.

Every provider is called through plain HTTPS (``urllib``) except ``anthropic``, which
uses the ``anthropic`` package already in ``requirements.txt``, so switching to Gemini
or Groq needs no new dependency.

API keys come from environment variables (``.env`` locally, Colab Secrets in Colab —
see :func:`load_api_keys`):

=========  ==================================  ==========================================
provider   key                                 where to get it
=========  ==================================  ==========================================
gemini     ``GEMINI_API_KEY`` (or GOOGLE_...)  https://aistudio.google.com/apikey (free)
groq       ``GROQ_API_KEY``                    https://console.groq.com/keys (free)
anthropic  ``ANTHROPIC_API_KEY``               https://console.anthropic.com/ (paid)
=========  ==================================  ==========================================

Public API:
    LLMSettings.from_config(cfg)  -> settings (provider, model, temperature, …)
    get_client(settings)          -> LLMClient | None (None = templates)
    LLMClient.complete_json(system, user) -> dict parsed from the model's JSON answer
    load_api_keys()               -> copies keys from Colab Secrets / .env into os.environ
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROVIDERS = ("gemini", "groq", "anthropic", "templates")

# Model names change often; these are defaults only, override with llm.models.<provider>.
DEFAULT_MODELS = {
    "gemini": "gemini-flash-latest",  # alias of the current Flash model (free tier)
    "groq": "llama-3.3-70b-versatile",
    "anthropic": "claude-haiku-4-5",
}
KEY_ENV = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "groq": ("GROQ_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


class LLMError(RuntimeError):
    """Any failure of an LLM call (network, quota, bad JSON). Callers fall back to templates."""


@dataclass
class LLMSettings:
    provider: str = "templates"
    model: str | None = None
    temperature: float = 0.2
    max_tokens: int = 8192
    timeout_s: float = 60.0
    max_retries: int = 3
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict | None, provider: str | None = None) -> LLMSettings:
        """Settings from the ``llm`` section of the config; ``provider`` overrides it."""
        llm = (cfg or {}).get("llm", cfg or {}) or {}
        prov = provider or os.environ.get("LLM_PROVIDER") or llm.get("provider") or "templates"
        prov = str(prov).lower()
        if prov not in PROVIDERS:
            raise ValueError(f"llm.provider must be one of {PROVIDERS}, got {prov!r}")
        models = llm.get("models") or {}
        return cls(
            provider=prov,
            model=models.get(prov) or DEFAULT_MODELS.get(prov),
            temperature=float(llm.get("temperature", 0.2)),
            max_tokens=int(llm.get("max_tokens", 8192)),
            timeout_s=float(llm.get("timeout_s", 60)),
            max_retries=int(llm.get("max_retries", 3)),
        )


def api_key(provider: str) -> str | None:
    for name in KEY_ENV.get(provider, ()):
        if os.environ.get(name):
            return os.environ[name]
    return None


def load_api_keys(env_file: str | Path | None = ".env") -> list[str]:
    """Put API keys into ``os.environ``: from Colab Secrets if running in Colab, else ``.env``.

    Returns the names of the keys that are now set. Never prints the keys.
    """
    names = [n for ns in KEY_ENV.values() for n in ns]
    try:  # Colab: Secrets panel (key icon on the left), "Notebook access" switched on
        from google.colab import userdata  # type: ignore

        for n in names:
            if not os.environ.get(n):
                try:
                    v = userdata.get(n)
                except Exception:  # secret missing or access not granted
                    v = None
                if v:
                    os.environ[n] = v
    except ImportError:
        pass
    if env_file and Path(env_file).exists():
        try:
            from dotenv import load_dotenv

            load_dotenv(env_file, override=False)
        except ImportError:
            pass
    return [n for n in names if os.environ.get(n)]


def _parse_json(text: str, key: str = "advice") -> dict:
    """The JSON object in the model's answer.

    Tolerates ```json fences and text around the object (e.g. the model "thinking out
    loud" before it): every ``{`` is tried with ``raw_decode``; an object with ``key``
    wins, else the largest object.
    """
    dec = json.JSONDecoder()
    found: list[dict] = []
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if key in obj:
                return obj
            found.append(obj)
    if found:
        return max(found, key=lambda o: len(json.dumps(o)))
    raise LLMError(f"no complete JSON object in the answer (cut off?): {text[:120]!r}")


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https URLs)
        return json.loads(resp.read().decode("utf-8"))


class LLMClient:
    """One provider. ``complete_json`` retries on 429 / 5xx with exponential backoff."""

    def __init__(self, settings: LLMSettings, key: str):
        self.s = settings
        self.key = key

    @property
    def name(self) -> str:
        return f"{self.s.provider}:{self.s.model}"

    def complete_json(self, system: str, user: str) -> dict:
        last: Exception | None = None
        for attempt in range(self.s.max_retries + 1):
            try:
                return _parse_json(self._call(system, user))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:300]
                last = LLMError(f"HTTP {e.code} from {self.s.provider}: {body}")
                if e.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError) as e:
                last = LLMError(f"network error: {e}")
            except LLMError as e:  # bad / cut-off JSON: one more try, no long wait
                last = e
                if attempt >= 1:
                    break
                continue
            if attempt < self.s.max_retries:
                time.sleep(min(60.0, 2.0 * 2**attempt))
        raise last or LLMError("unknown LLM error")

    # -- providers ------------------------------------------------------------------
    def _call(self, system: str, user: str) -> str:
        return getattr(self, f"_call_{self.s.provider}")(system, user)

    def _call_gemini(self, system: str, user: str) -> str:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.s.model}:generateContent"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": self.s.temperature,
                "maxOutputTokens": self.s.max_tokens,
                "responseMimeType": "application/json",
            },
        }
        out = _post_json(url, payload, {"x-goog-api-key": self.key}, self.s.timeout_s)
        try:
            cand = out["candidates"][0]
            parts = cand.get("content", {}).get("parts", [])
        except (KeyError, IndexError) as e:
            raise LLMError(f"unexpected Gemini answer: {str(out)[:300]}") from e
        # "thinking" models may return their reasoning as parts marked thought=True
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if cand.get("finishReason") == "MAX_TOKENS" and "}" not in text[-5:]:
            raise LLMError("answer cut off at llm.max_tokens (thinking tokens count too): raise it")
        return text

    def _call_groq(self, system: str, user: str) -> str:
        payload = {
            "model": self.s.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.s.temperature,
            "max_tokens": self.s.max_tokens,
            "response_format": {"type": "json_object"},
        }
        out = _post_json(
            "https://api.groq.com/openai/v1/chat/completions",
            payload,
            {"Authorization": f"Bearer {self.key}"},
            self.s.timeout_s,
        )
        try:
            return out["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"unexpected Groq answer: {str(out)[:300]}") from e

    def _call_anthropic(self, system: str, user: str) -> str:
        try:
            import anthropic
        except ImportError as e:
            raise LLMError("pip install anthropic") from e
        try:
            resp = anthropic.Anthropic(api_key=self.key).messages.create(
                model=self.s.model,
                max_tokens=self.s.max_tokens,
                temperature=self.s.temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except Exception as e:  # anthropic's own errors → one type for the caller
            raise LLMError(f"anthropic: {type(e).__name__}: {e}") from e
        return "".join(getattr(b, "text", "") for b in resp.content)


def get_client(settings: LLMSettings) -> LLMClient | None:
    """Client for the configured provider, or ``None`` (templates / no key)."""
    if settings.provider == "templates":
        return None
    key = api_key(settings.provider)
    if not key:
        return None
    return LLMClient(settings, key)
