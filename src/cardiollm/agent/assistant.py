"""High level entry point: one call per user turn.

Usage (also how the API uses it):

    from cardiollm.agent import CardioAssistant
    bot = CardioAssistant()                       # loads models from models/
    r = bot.ask("demo", "What does this ECG show?", ecg_signal=signal, sampling_rate=100)
    print(r["answer"])
    r = bot.ask("demo", "Is that dangerous?")      # same thread_id, so it remembers the ECG
"""

from __future__ import annotations

import uuid

import numpy as np
from langchain_core.messages import HumanMessage

from ..safety import DISCLAIMER
from .graph import build_graph
from .services import Services


class CardioAssistant:
    def __init__(self, services: Services | None = None, checkpointer=None):
        self.services = services or Services.from_settings()
        self.graph = build_graph(self.services, checkpointer)

    def ask(
        self,
        thread_id: str | None,
        message: str,
        vitals: dict | None = None,
        ecg_signal: np.ndarray | None = None,
        sampling_rate: int = 100,
    ) -> dict:
        thread_id = thread_id or uuid.uuid4().hex
        turn: dict = {"messages": [HumanMessage(message)]}
        if vitals:
            turn["vitals_input"] = vitals
        if ecg_signal is not None:
            turn["ecg_input"] = {"signal": np.asarray(ecg_signal, dtype=np.float32).tolist(), "sampling_rate": sampling_rate}
        state = self.graph.invoke(turn, config={"configurable": {"thread_id": thread_id}})
        return {
            "thread_id": thread_id,
            "answer": str(state["messages"][-1].content),
            "emergency": bool(state.get("emergency")),
            "ecg_findings": state.get("ecg_findings"),
            "risk_findings": state.get("risk_findings"),
            "sources": [
                {"n": i, "title": p["title"], "source": p["source"], "url": p.get("url", ""), "score": p.get("score")}
                for i, p in enumerate(state.get("retrieved", []), 1)
            ],
            "safety_notes": state.get("safety_notes", []),
            "disclaimer": DISCLAIMER,
        }
