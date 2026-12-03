"""Minimal client for any OpenAI compatible chat endpoint.

Default target is Ollama running locally (http://localhost:11434/v1), which
serves our fine-tuned model exported from notebook 03 as a GGUF file. The same
client works with Groq (fast hosted inference), LM Studio, vLLM or any other
OpenAI compatible API by changing LLM_BASE_URL, LLM_MODEL and LLM_API_KEY in .env.
"""

from __future__ import annotations

import httpx

from ..config import settings


class LLMError(RuntimeError):
    """The LLM endpoint could not be reached or returned an error."""


class ChatLLM:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.temperature = settings.llm_temperature if temperature is None else temperature
        self.max_tokens = max_tokens or settings.llm_max_tokens

    def chat(self, messages: list[dict]) -> str:
        """messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]"""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if settings.llm_reasoning_effort:  # reasoning models (Groq gpt-oss): keep the thinking short
            payload["reasoning_effort"] = settings.llm_reasoning_effort
        try:
            r = httpx.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=settings.llm_timeout_s,
            )
            r.raise_for_status()
            content = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if not content:
                raise LLMError("The model returned an empty answer (for reasoning models, raise LLM_MAX_TOKENS).")
            return content
        except (httpx.HTTPError, KeyError, IndexError) as exc:
            raise LLMError(f"LLM call to {self.base_url} ({self.model}) failed: {exc}") from exc
