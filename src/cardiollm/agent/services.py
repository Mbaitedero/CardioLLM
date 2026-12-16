"""Loads the models the graph needs and degrades gracefully when one is missing.

The app starts even if a notebook has not been run yet: the missing component
is reported by GET /health and its findings say "not available". This lets the
team work on the UI or the prompts before every model is trained.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional, Protocol

from ..config import settings

log = logging.getLogger(__name__)


class SupportsChat(Protocol):
    def chat(self, messages: list[dict]) -> str: ...


PROVIDERS = ("local", "groq")
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]")


_MODEL_NAME = re.compile(r"^[A-Za-z0-9._:/-]{1,100}$")


class ProviderUnavailable(ValueError):
    """The interface asked for a model provider that is unknown or not configured."""


def groq_llm(api_key: str, model: str | None = None):
    """A Groq client with the .env settings, and the key and model given (the model defaults to GROQ_MODEL)."""
    from ..llm import ChatLLM

    return ChatLLM(
        base_url=settings.groq_base_url,
        model=model or settings.groq_model,
        api_key=api_key,
        max_tokens=settings.groq_max_tokens,
        reasoning_effort=settings.groq_reasoning_effort,
        timeout_s=settings.groq_timeout_s,
    )


@dataclass
class Services:
    llm: SupportsChat  # the default model (LLM_* in .env): Qwen3.5 4B on this machine
    ecg: Optional[object] = None  # ECGAnalyzer
    risk: Optional[object] = None  # RiskModel
    retriever: Optional[object] = None  # Retriever
    cloud_llm: Optional[SupportsChat] = None  # Groq, used when the user switches it on (GROQ_* in .env)
    # Clients built for one request (Groq key or model typed in the interface), by request id.
    # Only the id goes into the graph config, so a typed key is never saved with the conversation.
    request_llms: dict = field(default_factory=dict)

    def llm_for(self, provider: str = "local", groq_key: str | None = None, groq_model: str | None = None) -> SupportsChat:
        """The model that answers this message: "local" (default) or "groq".

        groq_key and groq_model override GROQ_API_KEY and GROQ_MODEL for this message only
        (the Groq settings panel in the interface, e.g. after a rate limit)."""
        if provider == "local":
            return self.llm
        if provider != "groq":
            raise ProviderUnavailable(f"Unknown model provider {provider!r}; use one of {', '.join(PROVIDERS)}.")
        groq_key = (groq_key or "").strip() or None
        groq_model = (groq_model or "").strip() or None
        if groq_model and not _MODEL_NAME.match(groq_model):
            raise ProviderUnavailable("Invalid Groq model name.")
        if not groq_key and not groq_model:
            if self.cloud_llm is None:
                raise ProviderUnavailable(
                    "Groq is not available: set GROQ_API_KEY in .env, or enter a key in Groq settings."
                )
            return self.cloud_llm
        key = groq_key or getattr(self.cloud_llm, "api_key", None) or settings.groq_api_key
        if not key:
            raise ProviderUnavailable("Groq is not available: set GROQ_API_KEY in .env, or enter a key in Groq settings.")
        return groq_llm(key, groq_model or getattr(self.cloud_llm, "model", None))

    def providers(self) -> list[dict]:
        """What the interface's model switch shows. No key or URL is ever included."""
        local_url = getattr(self.llm, "base_url", settings.llm_base_url)
        return [
            {
                "id": "local",
                "label": "Local",
                "model": getattr(self.llm, "model", settings.llm_model),
                "available": True,
                "cloud": not any(h in local_url for h in _LOCAL_HOSTS),
            },
            {
                "id": "groq",
                "label": "Groq",
                "model": getattr(self.cloud_llm, "model", settings.groq_model),
                "available": self.cloud_llm is not None,
                "cloud": True,
            },
        ]

    @classmethod
    def from_settings(cls) -> "Services":
        from ..llm import ChatLLM

        ecg = risk = retriever = None
        if settings.ecg_model_path.exists():
            from ..ecg import ECGAnalyzer

            ecg = ECGAnalyzer(settings.ecg_model_path)
            log.info("ECG model loaded from %s", settings.ecg_model_path)
        else:
            log.warning("ECG model missing at %s (run notebook 01)", settings.ecg_model_path)
        if settings.risk_model_path.exists():
            from ..risk import RiskModel

            risk = RiskModel(settings.risk_model_path)
            log.info("Risk model loaded from %s", settings.risk_model_path)
        else:
            log.warning("Risk model missing at %s (run notebook 02)", settings.risk_model_path)
        try:
            from ..rag import Retriever

            retriever = Retriever()
        except Exception as exc:  # bad RETRIEVER_MODE, missing package, etc.
            log.warning("Retriever unavailable: %s", exc)
        cloud_llm = None
        if settings.groq_api_key:
            cloud_llm = groq_llm(settings.groq_api_key)
            log.info("Groq available from the interface switch (%s)", settings.groq_model)
        return cls(llm=ChatLLM(), ecg=ecg, risk=risk, retriever=retriever, cloud_llm=cloud_llm)

    def status(self) -> dict:
        return {
            "llm": f"{settings.llm_model} @ {settings.llm_base_url}",
            "groq": self.cloud_llm is not None,
            "ecg_model": self.ecg is not None,
            "risk_model": self.risk is not None,
            "knowledge_base": bool(self.retriever is not None and getattr(self.retriever, "ready", False)),
        }
