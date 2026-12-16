"""Minimal client for any OpenAI compatible chat endpoint.

Default target is Ollama running locally (http://localhost:11434/v1), which
serves our fine-tuned model exported from notebook 03 as a GGUF file. The same
client works with Groq (fast hosted inference), LM Studio, vLLM or any other
OpenAI compatible API by changing LLM_BASE_URL, LLM_MODEL and LLM_API_KEY in .env.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator

import httpx

from ..config import settings


log = logging.getLogger(__name__)

# Groq's free tier limits tokens per minute; a 429 usually clears within seconds.
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRIES = 3
MAX_WAIT_S = 20.0


class LLMError(RuntimeError):
    """The LLM endpoint could not be reached or returned an error.

    status: the HTTP status when the endpoint answered with an error (429 = rate limit,
    401 = key rejected), so the app can tell the user what to change."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class ChatLLM:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        timeout_s: float | None = None,
    ):
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.temperature = settings.llm_temperature if temperature is None else temperature
        self.max_tokens = max_tokens or settings.llm_max_tokens
        # None means "use .env"; "" turns it off (needed for models that are not reasoning models, e.g. Ollama).
        self.reasoning_effort = settings.llm_reasoning_effort if reasoning_effort is None else reasoning_effort
        self.timeout_s = timeout_s or settings.llm_timeout_s
        self.last_usage: dict = {}  # token counts of the last call, used by scripts/compare_llms.py

    def _payload(self, messages: list[dict], stream: bool = False) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:  # reasoning models (Groq gpt-oss): keep the thinking short
            payload["reasoning_effort"] = self.reasoning_effort
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        return payload

    def chat(self, messages: list[dict]) -> str:
        """messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]"""
        payload = self._payload(messages)
        for attempt in range(MAX_RETRIES + 1):
            try:
                r = httpx.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=self.timeout_s,
                )
            except httpx.TransportError as exc:  # network blip: retry, then give up
                if attempt < MAX_RETRIES:
                    log.warning("LLM network error (%s), retrying", exc)
                    time.sleep(2 * (attempt + 1))
                    continue
                raise LLMError(f"LLM call to {self.base_url} ({self.model}) failed: {exc}") from exc
            if r.status_code in RETRY_STATUSES and attempt < MAX_RETRIES:
                wait = _retry_after(r, default=2.0 * (attempt + 1))
                log.warning("LLM returned %s, retrying in %.1fs (attempt %d/%d)", r.status_code, wait, attempt + 1, MAX_RETRIES)
                time.sleep(wait)
                continue
            try:
                r.raise_for_status()
                data = r.json()
                content = (data["choices"][0]["message"].get("content") or "").strip()
                self.last_usage = data.get("usage") or {}
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                detail = r.text[:300] if r.status_code >= 400 else ""
                status = r.status_code if r.status_code >= 400 else None
                raise LLMError(f"LLM call to {self.base_url} ({self.model}) failed: {exc} {detail}", status=status) from exc
            if not content:
                raise LLMError("The model returned an empty answer (for reasoning models, raise LLM_MAX_TOKENS).")
            return content
        raise LLMError("unreachable")

    def stream(self, messages: list[dict]) -> Iterator[str]:
        """Same as chat(), but yields the answer piece by piece as the model writes it.

        On a CPU the first words arrive long before the full answer, so the user can start
        reading at once. Retries happen only before the first piece; after that an error
        is raised as LLMError, because part of the answer was already shown."""
        payload = self._payload(messages, stream=True)
        self.last_usage = {}
        for attempt in range(MAX_RETRIES + 1):
            got_text = False
            try:
                with httpx.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=self.timeout_s,
                ) as r:
                    if r.status_code in RETRY_STATUSES and attempt < MAX_RETRIES:
                        wait = _retry_after(r, default=2.0 * (attempt + 1))
                        log.warning("LLM returned %s, retrying in %.1fs (attempt %d/%d)", r.status_code, wait, attempt + 1, MAX_RETRIES)
                        time.sleep(wait)
                        continue
                    if r.status_code >= 400:
                        r.read()
                        raise LLMError(
                            f"LLM call to {self.base_url} ({self.model}) failed: HTTP {r.status_code} {r.text[:300]}",
                            status=r.status_code,
                        )
                    for line in r.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            event = json.loads(data)
                        except ValueError:
                            continue
                        if event.get("usage"):
                            self.last_usage = event["usage"]
                        for choice in event.get("choices") or []:
                            piece = (choice.get("delta") or {}).get("content") or ""
                            if piece:
                                got_text = True
                                yield piece
            except httpx.TransportError as exc:
                if not got_text and attempt < MAX_RETRIES:
                    log.warning("LLM network error (%s), retrying", exc)
                    time.sleep(2 * (attempt + 1))
                    continue
                raise LLMError(f"LLM call to {self.base_url} ({self.model}) failed: {exc}") from exc
            if not got_text:
                raise LLMError("The model returned an empty answer (for reasoning models, raise LLM_MAX_TOKENS).")
            return
        raise LLMError(f"LLM call to {self.base_url} ({self.model}) failed after {MAX_RETRIES} retries.")


def _retry_after(r: httpx.Response, default: float) -> float:
    """Seconds to wait, from Groq's retry-after header when present."""
    try:
        return min(float(r.headers.get("retry-after", default)), MAX_WAIT_S)
    except ValueError:
        return default
