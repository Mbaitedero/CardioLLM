"""Loads the models the graph needs and degrades gracefully when one is missing.

The app starts even if a notebook has not been run yet: the missing component
is reported by GET /health and its findings say "not available". This lets the
team work on the UI or the prompts before every model is trained.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Protocol

from ..config import settings

log = logging.getLogger(__name__)


class SupportsChat(Protocol):
    def chat(self, messages: list[dict]) -> str: ...


@dataclass
class Services:
    llm: SupportsChat
    ecg: Optional[object] = None  # ECGAnalyzer
    risk: Optional[object] = None  # RiskModel
    retriever: Optional[object] = None  # Retriever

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
        return cls(llm=ChatLLM(), ecg=ecg, risk=risk, retriever=retriever)

    def status(self) -> dict:
        return {
            "llm": f"{settings.llm_model} @ {settings.llm_base_url}",
            "ecg_model": self.ecg is not None,
            "risk_model": self.risk is not None,
            "knowledge_base": bool(self.retriever is not None and getattr(self.retriever, "ready", False)),
        }
