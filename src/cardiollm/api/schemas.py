"""Request and response models for the HTTP API (also the contract for the frontend)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Level = Literal["normal", "above_normal", "well_above_normal"]


class PatientVitals(BaseModel):
    age: int = Field(..., ge=18, le=110, description="Age in years")
    sex: Literal["female", "male"]
    height_cm: float = Field(..., ge=120, le=220)
    weight_kg: float = Field(..., ge=30, le=250)
    systolic_bp: int = Field(..., ge=70, le=260, description="Upper blood pressure value, mmHg")
    diastolic_bp: int = Field(..., ge=40, le=160, description="Lower blood pressure value, mmHg")
    cholesterol: Level = "normal"
    glucose: Level = "normal"
    smoker: bool = False
    alcohol: bool = False
    physically_active: bool = True


Provider = Literal["local", "groq"]


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    thread_id: Optional[str] = Field(None, description="Reuse to continue a conversation; omit to start a new one")
    vitals: Optional[PatientVitals] = None
    provider: Provider = Field("local", description="Model for this message: local (default) or groq (needs GROQ_API_KEY)")
    groq_model: Optional[str] = Field(
        None, max_length=100, description="Groq model for this message instead of GROQ_MODEL (Groq settings in the interface)"
    )


class Source(BaseModel):
    n: int
    title: str
    source: str
    url: str = ""
    score: Optional[float] = None


class AnsweredBy(BaseModel):
    provider: str
    model: str


class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    emergency: bool
    ecg_findings: Optional[dict] = None
    risk_findings: Optional[dict] = None
    sources: list[Source] = []
    safety_notes: list[str] = []
    doses_removed: int = 0
    answered_by: Optional[AnsweredBy] = None  # None for the fixed emergency message
    llm_error: Optional[str] = None  # rate_limit | key_rejected | unavailable when the model failed
    disclaimer: str
