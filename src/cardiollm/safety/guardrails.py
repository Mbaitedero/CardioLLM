"""Rule based safety layer around the LLM.

Two checks:
1. `detect_emergency` runs on the user's message BEFORE anything else. If it
   fires, the graph skips the LLM and returns a fixed emergency message. A fixed
   message is deliberate: it is instant, cannot hallucinate, and cannot be
   talked out of the advice.
2. `check_output` runs on the LLM answer AFTER generation and adds notes when
   the answer contains medication doses or sounds like a definitive diagnosis.

These are simple regular expressions, so they will miss some cases and flag a
few harmless ones. That trade-off (prefer false alarms over missed emergencies)
is discussed in docs/SAFETY.md. tests/test_safety.py documents the behaviour.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..config import settings

DISCLAIMER = (
    "CardioLLM is an educational project, not a medical device. It can be wrong. "
    "Always discuss results and symptoms with a qualified healthcare professional."
)

_FIRST_PERSON = re.compile(r"\b(i|i'm|im|i am|i've|ive|me|my|we|our)\b", re.I)

_EMERGENCY_PATTERNS: dict[str, list[re.Pattern]] = {
    "chest pain": [
        re.compile(r"\bchest\b.{0,40}\b(pain|pressure|tight\w*|crushing|squeez\w*|heavy|heaviness)\b", re.I),
        re.compile(r"\b(pain|pressure|tightness|crushing|heaviness)\b.{0,30}\bchest\b", re.I),
    ],
    "breathing difficulty": [
        re.compile(r"\b(can'?t|cannot|can not|unable to|struggling to|hard to)\s+(breathe|catch (my|his|her) breath)\b", re.I),
        re.compile(r"\b(severe|sudden)\s+(shortness of breath|breathlessness)\b", re.I),
        re.compile(r"\bgasping\b", re.I),
    ],
    "loss of consciousness": [
        re.compile(r"\b(fainted|passed out|blacked out|lost consciousness|collapsed|unconscious)\b", re.I),
    ],
    "stroke signs": [
        re.compile(r"\b(face|mouth|smile)\b.{0,20}\b(droop\w*)\b", re.I),
        re.compile(r"\bslurred speech\b", re.I),
        re.compile(r"\b(sudden\w*)\b.{0,30}\b(numb\w*|weak\w*|paraly\w*)\b", re.I),
        re.compile(r"\b(numb\w*|weak\w*)\b.{0,20}\bone side\b", re.I),
    ],
    "possible heart attack": [
        re.compile(r"\b(having|have|had)\s+a\s+heart attack\b", re.I),
    ],
}

_DOSE = re.compile(r"\b\d+(?:[.,]\d+)?\s?(mg|mcg|µg|ug|g|ml|units?|iu)\b", re.I)
_DEFINITIVE_DX = re.compile(
    r"\byou (definitely |certainly )?(have|are having|had) (a |an )?"
    r"(heart attack|myocardial infarction|atrial fibrillation|heart failure|stroke|coronary artery disease)\b",
    re.I,
)


@dataclass
class SafetyResult:
    emergency: bool = False
    categories: list[str] = field(default_factory=list)


def detect_emergency(message: str) -> SafetyResult:
    """Flag messages that describe an emergency happening to the user or someone with them.

    Requires a first-person word (I, my, we...) in the same sentence as the symptom,
    so educational questions such as "what causes chest pain?" do not trigger it.
    """
    found: list[str] = []
    for sentence in re.split(r"(?<=[.!?\n])\s*", message):
        if not _FIRST_PERSON.search(sentence):
            continue
        for category, patterns in _EMERGENCY_PATTERNS.items():
            if category not in found and any(p.search(sentence) for p in patterns):
                found.append(category)
    return SafetyResult(emergency=bool(found), categories=found)


def emergency_message(categories: list[str]) -> str:
    what = ", ".join(categories) if categories else "an emergency"
    return (
        f"What you describe ({what}) can be a medical emergency.\n\n"
        f"Please call {settings.emergency_number} or go to the nearest emergency department now. "
        "Do not drive yourself. If someone is unresponsive and not breathing normally, "
        "start CPR if you know how, and ask the emergency operator for guidance.\n\n"
        "I am an educational assistant and cannot assess an emergency. "
        "If this is a general question and nothing is happening right now, tell me and I will explain."
    )


def check_output(answer: str) -> list[str]:
    """Return safety notes to show alongside the LLM answer."""
    notes: list[str] = []
    if _DOSE.search(answer):
        notes.append("This answer mentions medication amounts. Only take doses prescribed by your doctor or pharmacist.")
    if _DEFINITIVE_DX.search(answer):
        notes.append("Only a clinician can confirm a diagnosis, using a full examination and tests.")
    return notes
