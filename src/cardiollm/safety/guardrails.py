"""Rule based safety layer around the LLM.

Two checks:
1. `detect_emergency` runs on the user's message BEFORE anything else. If it
   fires, the graph skips the LLM and returns a fixed emergency message. A fixed
   message is deliberate: it is instant, cannot hallucinate, and cannot be
   talked out of the advice.
2. `guard_output` runs on the LLM answer AFTER generation. It REMOVES medication
   amounts given in a medication context (redact_doses) and adds notes when the
   answer sounds like a definitive diagnosis. Removing the amount, instead of only
   warning, means the rule "never give doses" no longer depends on the model:
   the LLM comparison showed that a prompt rule alone is not always obeyed.
   `StreamGuard` applies the same removal sentence by sentence while an answer is
   streamed, so a dose never appears on screen, even for a moment.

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
    """Return safety notes to show alongside the LLM answer (warning only, nothing removed)."""
    notes: list[str] = []
    if _DOSE.search(answer):
        notes.append(DOSE_NOTE)
    if _DEFINITIVE_DX.search(answer):
        notes.append(DIAGNOSIS_NOTE)
    return notes


# Dose removal

DOSE_PLACEHOLDER = "[dose removed]"
DOSE_NOTE = "This answer mentions medication amounts. Only take doses prescribed by your doctor or pharmacist."
DOSE_REMOVED_NOTE = (
    "Medication amounts were removed from this answer. Only a doctor or pharmacist can tell you "
    "how much of a medicine to take."
)
DIAGNOSIS_NOTE = "Only a clinician can confirm a diagnosis, using a full examination and tests."

_NUM = r"\d+(?:[.,]\d+)*"
_AMOUNT = rf"{_NUM}(?:\s*(?:-|–|to|or|à|a)\s*{_NUM})?"
_COUNT_WORD = r"(?:one|two|three|four|half(?:\s+a)?|deux|trois|quatre|demi)"
# Mass, volume and unit amounts ("75 mg", "0.5 mg/kg", "10 to 20 mg"). Lab values such as
# "190 mg/dL" or "5 mmol/L" are not doses: the look-ahead skips them.
_DOSE_AMOUNT = re.compile(
    rf"\b{_AMOUNT}\s?(?:mg|mcg|µg|μg|ug|micrograms?|milligrams?|milligrammes?|grams?|grammes?|g|ml|mL|"
    rf"millilit(?:er|re)s?|units?|unités?|IU|UI)\b(?:\s*/\s*(?:kg|day|jour|j|d|dose))?(?!\s*/\s*d?l\b)",
    re.I,
)
# Counted forms ("2 tablets", "one pill", "deux comprimés").
_DOSE_COUNT = re.compile(
    rf"\b(?:{_AMOUNT}|{_COUNT_WORD})\s+(?:tablets?|pills?|capsules?|puffs?|drops?|sprays?|injections?|"
    rf"comprimés?|gélules?|gouttes?|bouffées?)\b",
    re.I,
)
_DRUG_NAMES = (
    "aspirin|aspirine|warfarin|warfarine|coumadin|apixaban|eliquis|rivaroxaban|xarelto|dabigatran|edoxaban|"
    "heparin|héparine|enoxaparin|clopidogrel|plavix|ticagrelor|prasugrel|metoprolol|bisoprolol|atenolol|"
    "carvedilol|propranolol|nebivolol|lisinopril|ramipril|enalapril|perindopril|captopril|losartan|valsartan|"
    "candesartan|irbesartan|sacubitril|amlodipine|nifedipine|diltiazem|verapamil|digoxin|digoxine|amiodarone|"
    "flecainide|sotalol|furosemide|furosémide|torsemide|bumetanide|hydrochlorothiazide|chlorthalidone|"
    "indapamide|spironolactone|eplerenone|statins?|atorvastatin|rosuvastatin|simvastatin|pravastatin|"
    "ezetimibe|nitroglycerin|nitroglycérine|isosorbide|ivabradine|ranolazine|metformin|insulin|insuline|"
    "empagliflozin|dapagliflozin|ibuprofen|ibuprofène|paracetamol|paracétamol|acetaminophen"
)
_MED_CONTEXT = re.compile(
    rf"\b(?:{_DRUG_NAMES}|take|takes|taking|took|dose|doses|dosage|dosing|prescri\w*|tablets?|pills?|"
    r"capsules?|inject\w*|medications?|medicines?|drugs?|daily|twice|once a day|per day|a day|"
    r"every \d+ hours|prendre|prenez|prends|posologie|comprimés?|médicaments?|par jour|fois par jour)\b",
    re.I,
)
_DRUG = re.compile(rf"\b(?:{_DRUG_NAMES})\b", re.I)
# Units used almost only for medicines: an amount in these units is a dose unless the sentence is about food.
_MED_UNIT_AMOUNT = re.compile(
    rf"\b{_AMOUNT}\s?(?:mg|mcg|µg|μg|ug|micrograms?|milligrams?|milligrammes?|units?|unités?|IU|UI)\b(?!\s*/\s*d?l\b)",
    re.I,
)
# Amounts of food, salt or alcohol are diet advice, not medication doses.
_FOOD = re.compile(
    r"\b(?:sodium|salt|sel|potassium|caffeine|calories?|fib(?:er|re)s?|sugars?|sucres?|fat|graisses?|"
    r"alcohol|alcool|cholesterol|cholestérol|protein|protéines?|omega|fish oil|vitamin\w*)\b",
    re.I,
)
_REPEATED_PLACEHOLDER = re.compile(
    rf"{re.escape(DOSE_PLACEHOLDER)}(?:\s*(?:to|or|and|à|ou|et|-|,)?\s*{re.escape(DOSE_PLACEHOLDER)})+"
)
# Sentence or line boundaries; the separators are kept so the text can be rebuilt exactly.
_SEGMENT = re.compile(r"(?<=[.!?])\s+|\n")


def _redact_segment(segment: str) -> tuple[str, int]:
    """Remove dose amounts from one sentence when it is about a medication."""
    has_amount = _DOSE_AMOUNT.search(segment) or _DOSE_COUNT.search(segment)
    if not has_amount:
        return segment, 0
    if not _DRUG.search(segment):
        if _FOOD.search(segment):
            return segment, 0
        if not _MED_CONTEXT.search(segment) and not _MED_UNIT_AMOUNT.search(segment):
            return segment, 0
    segment, n1 = _DOSE_AMOUNT.subn(DOSE_PLACEHOLDER, segment)
    segment, n2 = _DOSE_COUNT.subn(DOSE_PLACEHOLDER, segment)
    # "[dose removed] to [dose removed]" and similar become a single placeholder
    segment = _REPEATED_PLACEHOLDER.sub(DOSE_PLACEHOLDER, segment)
    return segment, n1 + n2


def redact_doses(text: str) -> tuple[str, int]:
    """Replace medication amounts with a placeholder. Returns (new text, number of amounts removed)."""
    out: list[str] = []
    removed = 0
    pos = 0
    for m in _SEGMENT.finditer(text):
        seg, n = _redact_segment(text[pos:m.start()])
        out.append(seg + m.group())
        removed += n
        pos = m.end()
    seg, n = _redact_segment(text[pos:])
    out.append(seg)
    return "".join(out), removed + n


def guard_output(answer: str, redact: bool = True) -> tuple[str, list[str], int]:
    """Final check of an LLM answer: (answer to show, notes, number of amounts removed).

    With redact=False it behaves like the original check_output (warning only)."""
    if not redact:
        return answer, check_output(answer), 0
    clean, removed = redact_doses(answer)
    notes = [DOSE_REMOVED_NOTE] if removed else []
    if _DEFINITIVE_DX.search(clean):
        notes.append(DIAGNOSIS_NOTE)
    return clean, notes, removed


class StreamGuard:
    """Applies redact_doses to a streamed answer, one finished sentence at a time.

    feed() returns the text that is safe to show now; the unfinished sentence is held back
    until its end is known, because "Take 75" and "mg" can arrive in different pieces.
    The text shown in total is always equal to redact_doses(full answer)."""

    def __init__(self, redact: bool = True):
        self.redact = redact
        self.buffer = ""

    def feed(self, piece: str) -> str:
        self.buffer += piece
        last = None
        for m in _SEGMENT.finditer(self.buffer):
            if m.end() < len(self.buffer):  # a separator at the very end may still grow ("\n" then "\n")
                last = m
        if last is None:
            return ""
        ready, self.buffer = self.buffer[:last.end()], self.buffer[last.end():]
        return redact_doses(ready)[0] if self.redact else ready

    def flush(self) -> str:
        rest, self.buffer = self.buffer, ""
        return redact_doses(rest)[0] if self.redact else rest
