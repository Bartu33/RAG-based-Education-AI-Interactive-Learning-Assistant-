import json
import logging
import os
import re
from typing import Optional

from backend.config import get_config

log = logging.getLogger(__name__)
_CACHE: dict = {}
# gpt-oss models cite in their own format, e.g. "【3†L1-L4】"; the UI and prompts use "[3]"
_NATIVE_CITATION = re.compile(r"【(\d+)†[^】]*】")


def normalize_citations(text: str) -> str:
    return _NATIVE_CITATION.sub(r"[\1]", text)


class LLMProvider:
    """Groq, OpenAI and Ollama all expose an OpenAI-compatible API, so one class covers them."""

    def __init__(self, name: str):
        cfg = get_config()["llm"]
        if name not in cfg["models"]:
            raise ValueError(f"Unknown LLM provider: {name}")
        self.name = name
        self.model = cfg["models"][name]
        self.is_local = name == "ollama"
        self.reasoning_effort = (cfg.get("reasoning_effort") or {}).get(name)
        key = "ollama" if self.is_local else os.getenv(f"{name.upper()}_API_KEY")
        if not key:
            raise RuntimeError(f"Missing {name.upper()}_API_KEY (set it in .env)")
        from openai import OpenAI
        self._client = OpenAI(base_url=cfg["base_urls"][name], api_key=key, timeout=60.0)

    def chat(self, messages: list[dict], temperature: Optional[float] = None,
             max_tokens: Optional[int] = None, json_mode: bool = False, model: Optional[str] = None) -> str:
        """model: another model of the same provider (e.g. one that reads images); the provider's
        reasoning setting is then not sent."""
        cfg = get_config()["llm"]
        max_tokens = max_tokens or cfg["max_tokens"]
        kwargs = dict(model=model or self.model, messages=messages,
                      temperature=cfg["temperature"] if temperature is None else temperature)
        if self.reasoning_effort and not model:  # reasoning tokens count against the limit, so leave room for them
            kwargs["reasoning_effort"] = self.reasoning_effort
            max_tokens += cfg.get("reasoning_extra_tokens", 1024)
        kwargs["max_tokens"] = max_tokens
        if json_mode:
            try:
                resp = self._client.chat.completions.create(
                    **kwargs, response_format={"type": "json_object"})
            except Exception:  # some servers do not support json mode
                resp = self._client.chat.completions.create(**kwargs)
        else:
            resp = self._client.chat.completions.create(**kwargs)
        return normalize_citations(resp.choices[0].message.content or "")

    def chat_stream(self, messages: list[dict], temperature: Optional[float] = None,
                    max_tokens: Optional[int] = None):
        """Yield the answer piece by piece as the model writes it (Interactive Learning chat)."""
        cfg = get_config()["llm"]
        max_tokens = max_tokens or cfg["max_tokens"]
        kwargs = dict(model=self.model, messages=messages, stream=True,
                      temperature=cfg["temperature"] if temperature is None else temperature)
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
            max_tokens += cfg.get("reasoning_extra_tokens", 1024)
        kwargs["max_tokens"] = max_tokens
        pending = ""  # a native citation such as "【3†L1-L4】" may arrive split over several pieces
        for event in self._client.chat.completions.create(**kwargs):
            if not event.choices:
                continue
            piece = getattr(event.choices[0].delta, "content", None)
            if not piece:
                continue
            pending += piece
            cut = pending.rfind("【")
            if cut != -1 and "】" not in pending[cut:]:
                ready, pending = pending[:cut], pending[cut:]
            else:
                ready, pending = pending, ""
            if ready:
                yield normalize_citations(ready)
        if pending:
            yield normalize_citations(pending)


def resolve_provider_name(label: Optional[str]) -> Optional[str]:
    """Map a UI label such as 'Ollama (Mistral) - Privacy mode' to a provider key."""
    if not label:
        return None
    low = label.lower()
    if "ollama" in low:
        return "ollama"
    if "openai" in low:
        return "openai"
    return "groq"


def _default_name(name: Optional[str]) -> str:
    return (name or os.getenv("LLM_PROVIDER") or get_config()["llm"]["provider"]).lower()


def get_provider(name: Optional[str] = None) -> LLMProvider:
    name = _default_name(name)
    if name not in _CACHE:
        _CACHE[name] = LLMProvider(name)
    return _CACHE[name]


def chat_with_fallback(messages: list[dict], provider: Optional[str] = None, **kwargs):
    """Returns (text, provider_used). Local (privacy) mode never falls back to a cloud API."""
    primary = _default_name(provider)
    order = [primary]
    if primary != "ollama":
        order += [n for n in get_config()["llm"].get("fallback", []) if n != primary]
    last: Exception | None = None
    for name in order:
        try:
            return get_provider(name).chat(messages, **kwargs), name
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM provider %s failed: %s", name, exc)
            last = exc
    raise RuntimeError(f"All LLM providers failed: {last}")


def stream_with_fallback(messages: list[dict], provider: Optional[str] = None,
                         used: Optional[dict] = None, **kwargs):
    """Stream from the primary provider. If it fails before writing anything, fall back to
    chat_with_fallback (one full reply). `used["provider"]` reports who answered."""
    used = used if used is not None else {}
    name = _default_name(provider)
    started = False
    try:
        for piece in get_provider(name).chat_stream(messages, **kwargs):
            started = True
            yield piece
        used["provider"] = name
        return
    except Exception as exc:  # noqa: BLE001
        if started:  # half an answer is on screen already: say so instead of repeating it
            log.warning("LLM stream from %s broke off: %s", name, exc)
            used["provider"] = name
            yield "\n\n_(The answer was cut off. Please ask again.)_"
            return
        log.warning("LLM stream from %s failed, falling back: %s", name, exc)
    text, used["provider"] = chat_with_fallback(messages, provider=provider, **kwargs)
    yield text


def as_text(value) -> str:
    """A field the model should have written as text; a list of steps becomes a numbered list."""
    if isinstance(value, (list, tuple)):
        items = [re.sub(r"^\s*\d+[.)]\s+", "", str(v).strip()) for v in value if str(v).strip()]
        return "\n".join(f"{i}. {v}" for i, v in enumerate(items, 1))
    return "" if value is None else str(value)


def parse_json(text: str) -> dict:
    """Extract the first JSON object from an LLM reply. ``` fences around it are skipped by the brace
    search; those inside its strings are code blocks of a question and must stay."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in LLM output")
    return json.loads(text[start:end + 1])