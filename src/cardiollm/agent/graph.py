"""The LangGraph conversation graph: the "brain" that orchestrates every component.

    START
      |
    input_guard ........ is the user describing an emergency?
      |  yes ............................ emergency ... fixed safety message ... END
      |  no
    run_tools .......... analyse a new ECG upload and/or score new vitals
      |
    retrieve ........... fetch knowledge base passages (question + findings)
      |
    generate ........... LLM answers using findings, passages and chat history
      |
    output_guard ....... remove medication amounts, add notes (doses, definitive diagnosis)
      |
     END

Each node is a plain function that receives the current state and returns only
the fields it changes. See docs/ARCHITECTURE.md for the design reasoning.

Model choice: configurable "provider" ("local" by default, or "groq" when the user switches
it on in the interface) picks the model for this message. Every other step, the safety
checks included, is the same for both.

Streaming: when the graph is run with configurable "stream_tokens" set to True and
stream_mode "custom" (CardioAssistant.ask_stream), the generate node sends the answer
piece by piece. Every piece goes through StreamGuard first, so the text shown while
streaming is exactly the text the output guard keeps at the end.
"""

from __future__ import annotations

import logging

import numpy as np
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from ..config import settings
from ..ecg.labels import ECG_LABEL_DESCRIPTIONS
from ..ecg.preprocessing import to_model_input
from ..llm import LLMError, build_system_message
from ..safety import StreamGuard, detect_emergency, emergency_message, guard_output
from .services import Services
from .state import CardioState
from .threads import now_iso

log = logging.getLogger(__name__)

LLM_UNAVAILABLE = (
    "Sorry, I could not reach the language model right now. "
    "Your findings are still shown below; please try again in a moment."
)
GROQ_RATE_LIMIT = (
    "Groq's rate limit was reached for this model. Wait a minute and send again, "
    "or choose another Groq model or key in Groq settings, or switch Groq off to use the local model."
)
GROQ_KEY_REJECTED = "Groq rejected the API key. Check the key in Groq settings or in .env, or switch Groq off."


def _failure(exc: LLMError, provider: str) -> tuple[str, str]:
    """(message shown to the user, llm_error code) for a failed LLM call."""
    status = getattr(exc, "status", None)
    if provider == "groq" and status == 429:
        return GROQ_RATE_LIMIT, "rate_limit"
    if provider == "groq" and status in (401, 403):
        return GROQ_KEY_REJECTED, "key_rejected"
    return LLM_UNAVAILABLE, "unavailable"


def _last_user_text(state: CardioState) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return ""


def _to_chat_dicts(messages: list[AnyMessage]) -> list[dict]:
    role = {"human": "user", "ai": "assistant"}
    return [{"role": role[m.type], "content": str(m.content)} for m in messages if m.type in role]


def build_graph(services: Services, checkpointer=None):
    """Compile the graph. Pass a checkpointer to persist conversations (default: in memory)."""

    def input_guard(state: CardioState) -> dict:
        result = detect_emergency(_last_user_text(state))
        return {
            "emergency": result.emergency,
            "emergency_categories": result.categories,
            "safety_notes": [],
            "doses_removed": 0,
            "answered_by": None,
            "llm_error": None,
        }

    def emergency(state: CardioState) -> dict:
        msg = AIMessage(
            emergency_message(state.get("emergency_categories", [])),
            additional_kwargs={"emergency": True, "sources": [], "safety_notes": [], "time": now_iso()},
        )
        return {"messages": [msg], "retrieved": []}

    def run_tools(state: CardioState) -> dict:
        updates: dict = {}
        ecg_in = state.get("ecg_input")
        if ecg_in:
            try:  # keep a 100 Hz copy so the conversation can be reopened with its ECG drawn
                strip = to_model_input(np.asarray(ecg_in["signal"], dtype=np.float32), int(ecg_in.get("sampling_rate", 100)))
                updates["ecg_strip"] = {
                    "name": ecg_in.get("name", "ECG"),
                    "sampling_rate": 100,
                    "leads": np.round(strip, 3).tolist(),
                }
            except Exception:
                log.warning("Could not store the ECG strip", exc_info=True)
            if services.ecg is None:
                updates["ecg_findings"] = {"summary": "An ECG was uploaded but the ECG model is not available.", "error": True}
            else:
                try:
                    signal = np.asarray(ecg_in["signal"], dtype=np.float32)
                    updates["ecg_findings"] = services.ecg.predict(signal, int(ecg_in.get("sampling_rate", 100))).to_dict()
                except Exception as exc:
                    log.exception("ECG analysis failed")
                    updates["ecg_findings"] = {"summary": f"The ECG could not be analysed ({exc}).", "error": True}
            updates["ecg_input"] = None  # consumed: do not re-analyse on the next turn
        vitals = state.get("vitals_input")
        if vitals:
            if services.risk is None:
                updates["risk_findings"] = {"summary": "Vitals were provided but the risk model is not available.", "error": True}
            else:
                updates["risk_findings"] = services.risk.predict(vitals).to_dict()
            updates["vitals_input"] = None
        return updates

    def retrieve(state: CardioState) -> dict:
        if services.retriever is None:
            return {"retrieved": []}
        query = _last_user_text(state)
        ecg = state.get("ecg_findings") or {}
        # Add the names of flagged ECG labels so "what does my result mean?" retrieves the right topic.
        for label in ecg.get("positive_labels", []):
            query += " " + ECG_LABEL_DESCRIPTIONS.get(label, label).split(":")[0]
        return {"retrieved": services.retriever.search(query)}

    def generate(state: CardioState, config: RunnableConfig) -> dict:
        system = build_system_message(state.get("ecg_findings"), state.get("risk_findings"), state.get("retrieved", []))
        history = _to_chat_dicts(state.get("messages", [])[-settings.history_messages:])
        messages = [{"role": "system", "content": system}] + history
        configurable = config.get("configurable") or {}
        provider = configurable.get("provider") or "local"
        request_id = configurable.get("llm_request")
        llm = services.request_llms.get(request_id) if request_id else None
        llm = llm or services.llm_for(provider)
        answered_by = {"provider": provider, "model": str(getattr(llm, "model", ""))}
        if configurable.get("stream_tokens"):
            answer, error = _generate_streaming(llm, messages, provider)
            return {"messages": [AIMessage(answer)], "answered_by": answered_by, "llm_error": error}
        error = None
        try:
            answer = llm.chat(messages)
        except LLMError as exc:
            log.error("%s", exc)
            answer, error = _failure(exc, provider)
        return {"messages": [AIMessage(answer)], "answered_by": answered_by, "llm_error": error}

    def _generate_streaming(llm, messages: list[dict], provider: str) -> tuple[str, str | None]:
        """Send the answer to the client while it is written; return the full raw answer."""
        write = get_stream_writer()
        guard = StreamGuard(redact=settings.safety_redact_doses)
        parts: list[str] = []
        try:
            if not hasattr(llm, "stream"):  # e.g. a test double: one piece
                pieces = [llm.chat(messages)]
            else:
                pieces = llm.stream(messages)
            for piece in pieces:
                parts.append(piece)
                safe = guard.feed(piece)
                if safe:
                    write({"type": "token", "text": safe})
        except LLMError as exc:
            log.error("%s", exc)
            if not parts:
                message, error = _failure(exc, provider)
                write({"type": "token", "text": message})
                return message, error
            parts.append("\n\n(The answer was interrupted. Please try again.)")
            guard.feed(parts[-1])
        rest = guard.flush()
        if rest:
            write({"type": "token", "text": rest})
        return "".join(parts), None

    def output_guard(state: CardioState) -> dict:
        last = state["messages"][-1]
        answer, notes, removed = guard_output(str(last.content), redact=settings.safety_redact_doses)
        sources = [
            {"n": i, "title": p["title"], "source": p["source"], "url": p.get("url", ""), "score": p.get("score")}
            for i, p in enumerate(state.get("retrieved", []), 1)
        ]
        # Same id: add_messages replaces the answer with a copy that carries its sources and notes,
        # so a reopened conversation shows them under the right answer.
        # The saved answer is the guarded one: a reopened conversation never shows a removed dose.
        annotated = AIMessage(
            answer,
            id=last.id,
            additional_kwargs={
                "emergency": False,
                "sources": sources,
                "safety_notes": notes,
                "answered_by": state.get("answered_by"),
                "time": now_iso(),
            },
        )
        return {"safety_notes": notes, "doses_removed": removed, "messages": [annotated]}

    g = StateGraph(CardioState)
    g.add_node("input_guard", input_guard)
    g.add_node("emergency", emergency)
    g.add_node("run_tools", run_tools)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_node("output_guard", output_guard)

    g.add_edge(START, "input_guard")
    g.add_conditional_edges("input_guard", lambda s: "emergency" if s.get("emergency") else "run_tools")
    g.add_edge("emergency", END)
    g.add_edge("run_tools", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "output_guard")
    g.add_edge("output_guard", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
