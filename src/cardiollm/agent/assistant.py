"""High level entry point: one call per user turn, plus the conversation list.

Usage (also how the API uses it):

    from cardiollm.agent import CardioAssistant
    bot = CardioAssistant(db_path="data/conversations.sqlite")   # persistent; omit for in-memory
    r = bot.ask("demo", "What does this ECG show?", ecg_signal=signal, sampling_rate=100, ecg_name="a.npy")
    print(r["answer"])
    r = bot.ask("demo", "Is that dangerous?")      # same thread_id, so it remembers the ECG
    r = bot.ask("demo", "Explain more", provider="groq")   # this message answered by Groq (GROQ_API_KEY set)
    for event in bot.ask_stream("demo", "What should I ask my doctor?"):   # answer piece by piece
        print(event)            # {"type": "token", "text": ...} ... then {"type": "done", ...same fields as ask()}
    bot.list_threads(); bot.get_thread("demo"); bot.delete_thread("demo")

Conversations are stored in one SQLite file: LangGraph's checkpoints (the full state of
every conversation) and a small table of titles and dates (threads.py). They survive API
restarts, and nothing leaves the machine.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from langchain_core.messages import HumanMessage

from ..safety import DISCLAIMER
from .graph import build_graph
from .services import Services
from .threads import ThreadStore, now_iso


def _open_checkpointer(db_path: str | Path | None):
    """SQLite checkpointer (file or in memory); falls back to LangGraph's MemorySaver if the package is missing."""
    target = ":memory:" if db_path is None else str(db_path)
    if db_path is not None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, check_same_thread=False)
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        return SqliteSaver(conn), conn
    except ImportError:  # pragma: no cover
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver(), conn


class CardioAssistant:
    def __init__(self, services: Services | None = None, db_path: str | Path | None = None):
        self.services = services or Services.from_settings()
        self.checkpointer, conn = _open_checkpointer(db_path)
        self.threads = ThreadStore(conn)
        self.graph = build_graph(self.services, self.checkpointer)

    @staticmethod
    def _config(thread_id: str, provider: str = "local") -> dict:
        return {"configurable": {"thread_id": thread_id, "provider": provider}}

    def _prepare(self, thread_id, provider, groq_key, groq_model) -> dict:
        """Graph config for one message. A Groq key or model from the interface gets a client of
        its own for this message only; the graph receives just a random id for it, so the key is
        never written to the conversation database."""
        llm = self.services.llm_for(provider, groq_key, groq_model)
        config = self._config(thread_id or uuid.uuid4().hex, provider)
        if llm is not self.services.llm and llm is not self.services.cloud_llm:  # built for this message
            request_id = uuid.uuid4().hex
            self.services.request_llms[request_id] = llm
            config["configurable"]["llm_request"] = request_id
        return config

    def _release(self, config: dict) -> None:
        self.services.request_llms.pop(config["configurable"].get("llm_request"), None)

    def providers(self) -> list[dict]:
        """Models the interface can switch between (see Services.providers)."""
        return self.services.providers()

    def ask(
        self,
        thread_id: str | None,
        message: str,
        vitals: dict | None = None,
        ecg_signal: np.ndarray | None = None,
        sampling_rate: int = 100,
        ecg_name: str = "ECG",
        provider: str = "local",
        groq_key: str | None = None,
        groq_model: str | None = None,
    ) -> dict:
        config = self._prepare(thread_id, provider, groq_key, groq_model)  # raises ProviderUnavailable first
        thread_id = config["configurable"]["thread_id"]
        turn = self._turn(message, vitals, ecg_signal, sampling_rate, ecg_name)
        try:
            state = self.graph.invoke(turn, config=config)
        finally:
            self._release(config)
        return self._finish(thread_id, message, state, ecg_signal is not None, ecg_name)

    def ask_stream(
        self,
        thread_id: str | None,
        message: str,
        vitals: dict | None = None,
        ecg_signal: np.ndarray | None = None,
        sampling_rate: int = 100,
        ecg_name: str = "ECG",
        provider: str = "local",
        groq_key: str | None = None,
        groq_model: str | None = None,
    ) -> Iterator[dict]:
        """Like ask(), but yields {"type": "token", "text": ...} while the answer is written,
        then one {"type": "done", ...} event with the same fields as ask() returns.
        The tokens have already been through the dose guard (see graph.py)."""
        config = self._prepare(thread_id, provider, groq_key, groq_model)
        thread_id = config["configurable"]["thread_id"]
        turn = self._turn(message, vitals, ecg_signal, sampling_rate, ecg_name)
        config["configurable"]["stream_tokens"] = True
        state: dict = {}
        try:
            for mode, chunk in self.graph.stream(turn, config=config, stream_mode=["custom", "values"]):
                if mode == "custom":
                    yield chunk
                else:
                    state = chunk
        finally:
            self._release(config)
        yield {"type": "done", **self._finish(thread_id, message, state, ecg_signal is not None, ecg_name)}

    @staticmethod
    def _turn(message, vitals, ecg_signal, sampling_rate, ecg_name) -> dict:
        meta = {"time": now_iso()}
        if ecg_signal is not None:
            meta["ecg_name"] = ecg_name
        if vitals:
            meta["vitals"] = vitals
        turn: dict = {"messages": [HumanMessage(message, additional_kwargs=meta)]}
        if vitals:
            turn["vitals_input"] = vitals
        if ecg_signal is not None:
            turn["ecg_input"] = {
                "signal": np.asarray(ecg_signal, dtype=np.float32).tolist(),
                "sampling_rate": sampling_rate,
                "name": ecg_name,
            }
        return turn

    def _finish(self, thread_id: str, message: str, state: dict, has_ecg: bool, ecg_name: str) -> dict:
        # The title is set on the first message; an ECG chat is named after its file so chats stay distinguishable.
        self.threads.touch(thread_id, f"{ecg_name}: {message}" if has_ecg else message)
        return {
            "thread_id": thread_id,
            "answer": str(state["messages"][-1].content),
            "emergency": bool(state.get("emergency")),
            "ecg_findings": state.get("ecg_findings"),
            "risk_findings": state.get("risk_findings"),
            "sources": state["messages"][-1].additional_kwargs.get("sources", []),
            "safety_notes": state.get("safety_notes", []),
            "doses_removed": int(state.get("doses_removed") or 0),
            "answered_by": state.get("answered_by"),
            "llm_error": state.get("llm_error"),
            "disclaimer": DISCLAIMER,
        }

    # Conversation list (ChatGPT-style sidebar)

    def list_threads(self) -> list[dict]:
        return self.threads.list()

    def get_thread(self, thread_id: str) -> dict | None:
        """Everything the interface needs to reopen a conversation."""
        info = self.threads.get(thread_id)
        if info is None:
            return None
        values = self.graph.get_state(self._config(thread_id)).values or {}
        messages = []
        for m in values.get("messages", []):
            if m.type not in {"human", "ai"}:
                continue
            k = m.additional_kwargs or {}
            item = {"role": "user" if m.type == "human" else "assistant", "text": str(m.content), "time": k.get("time")}
            if m.type == "human":
                item.update({"ecg_name": k.get("ecg_name"), "vitals": k.get("vitals")})
            else:
                item.update(
                    {
                        "emergency": bool(k.get("emergency", False)),
                        "sources": k.get("sources", []),
                        "safety_notes": k.get("safety_notes", []),
                        "answered_by": k.get("answered_by"),
                    }
                )
            messages.append(item)
        return {
            **info,
            "messages": messages,
            "ecg_findings": values.get("ecg_findings"),
            "risk_findings": values.get("risk_findings"),
            "ecg_strip": values.get("ecg_strip"),
            "disclaimer": DISCLAIMER,
        }

    def delete_thread(self, thread_id: str) -> bool:
        existed = self.threads.delete(thread_id)
        if hasattr(self.checkpointer, "delete_thread"):
            self.checkpointer.delete_thread(thread_id)
        return existed
