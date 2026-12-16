"""The state that flows through the LangGraph conversation graph.

LangGraph saves this state per conversation (thread_id) with a checkpointer,
so anything stored here survives across turns. That is how a follow-up
question like "is that dangerous?" still knows about the ECG uploaded earlier.

Field lifecycle
    messages          whole chat history; new messages are APPENDED (add_messages reducer)
    ecg_input         a NEW upload for this turn only; cleared once analysed
    vitals_input      NEW vitals for this turn only; cleared once scored
    ecg_findings      latest ECG result, kept for the rest of the conversation
    ecg_strip         that ECG resampled to 100 Hz (12 x 1000, mV) so the interface can redraw it later
    risk_findings     latest risk result, kept for the rest of the conversation
    retrieved         knowledge base passages for the current turn
    emergency         set by the input safety check for the current turn
    emergency_categories, safety_notes   details for the current turn
    doses_removed     medication amounts the output guard removed from the current answer
    llm_error         "rate_limit" | "key_rejected" | "unavailable" when the model failed this turn, else None
    answered_by       {"provider": "local"|"groq", "model": str} of the current answer (None for emergencies)
"""

from __future__ import annotations

from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class CardioState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    ecg_input: Optional[dict]  # {"signal": [[...12 values...], ...], "sampling_rate": int, "name": str}
    vitals_input: Optional[dict]  # see api/schemas.py PatientVitals
    ecg_findings: Optional[dict]
    ecg_strip: Optional[dict]  # {"name": str, "sampling_rate": 100, "leads": [[1000 floats] x 12]}
    risk_findings: Optional[dict]
    retrieved: list[dict]
    emergency: bool
    emergency_categories: list[str]
    safety_notes: list[str]
    doses_removed: int
    answered_by: Optional[dict]
    llm_error: Optional[str]
