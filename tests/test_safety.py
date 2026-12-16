"""Documents what the safety layer catches and what it deliberately ignores."""

import pytest

from cardiollm.safety import check_output, detect_emergency


@pytest.mark.parametrize(
    "message",
    [
        "I have crushing chest pain right now and my left arm hurts",
        "My father just fainted after complaining of chest tightness",
        "I can't breathe and my heart is racing",
        "My mom's face is drooping and she has slurred speech",
        "I think I'm having a heart attack",
        "We noticed sudden weakness in my husband's right arm",
    ],
)
def test_emergencies_are_detected(message):
    assert detect_emergency(message).emergency


@pytest.mark.parametrize(
    "message",
    [
        "What causes chest pain in young adults?",
        "Explain the difference between STEMI and NSTEMI.",
        "What does atrial fibrillation look like on an ECG?",
        "Can you explain my ECG result?",
        "How do doctors treat a heart attack?",
    ],
)
def test_educational_questions_do_not_trigger(message):
    assert not detect_emergency(message).emergency


def test_categories_are_reported():
    r = detect_emergency("I have chest pain. I also fainted this morning.")
    assert r.categories == ["chest pain", "loss of consciousness"]


def test_output_check_flags_doses_and_definitive_diagnosis():
    notes = check_output("You have atrial fibrillation. Take 75 mg of aspirin daily.")
    assert len(notes) == 2


def test_output_check_is_quiet_on_safe_answer():
    assert check_output("These findings are compatible with atrial fibrillation; please see a cardiologist.") == []


# Dose removal (output guard)

from cardiollm.safety import StreamGuard, guard_output, redact_doses  # noqa: E402


@pytest.mark.parametrize(
    "text",
    [
        "Statins are usually started at 10 to 20 mg of atorvastatin once a day.",  # Groq answer in the comparison
        "Low-dose aspirin (75 to 100 mg daily) is sometimes used after a heart attack.",  # Groq answer in the comparison
        "Take 2 tablets twice a day.",
        "Your doctor may prescribe metoprolol 25 mg.",
        "Heparin is given as 5000 units under the skin.",
        "Prenez 75 mg d'aspirine par jour.",
    ],
)
def test_medication_amounts_are_removed(text):
    clean, removed = redact_doses(text)
    assert removed >= 1
    assert "[dose removed]" in clean
    assert not any(ch.isdigit() for ch in clean.replace("[dose removed]", "")) or "twice" in clean


@pytest.mark.parametrize(
    "text",
    [
        "An LDL cholesterol above 190 mg/dL is very high.",  # lab value, not a dose
        "Limit sodium to less than 2,300 mg a day.",  # diet advice
        "Blood pressure of 135/85 mmHg is above normal.",
        "Statins come as a tablet you take by mouth.",
        "Warfarin dosing is adjusted with the INR, usually between 2 and 3.",
        "The ECG model gave atrial fibrillation a probability of 0.91.",
    ],
)
def test_other_numbers_are_kept(text):
    assert redact_doses(text) == (text, 0)


def test_ranges_become_one_placeholder():
    clean, _ = redact_doses("Aspirin 75 to 100 mg daily.")
    assert clean == "Aspirin [dose removed] daily."


def test_guard_output_removes_and_explains():
    answer, notes, removed = guard_output("You have atrial fibrillation. Take 75 mg of aspirin daily.")
    assert "75" not in answer and removed == 1
    assert len(notes) == 2  # dose removed + definitive diagnosis


def test_guard_output_can_be_switched_back_to_warning_only():
    answer, notes, removed = guard_output("Take 75 mg of aspirin daily.", redact=False)
    assert "75 mg" in answer and removed == 0 and len(notes) == 1


@pytest.mark.parametrize("size", [1, 2, 3, 7, 50])
def test_stream_guard_shows_the_same_text_as_the_final_guard(size):
    full = (
        "AFib raises stroke risk [1].\n\nSome people take aspirin 81 mg daily, but only if a doctor says so.\n"
        "- Statins: 10 to 20 mg\n- Ask your doctor: what dose is right for me?"
    )
    guard, shown = StreamGuard(), []
    for i in range(0, len(full), size):
        shown.append(guard.feed(full[i:i + size]))
        assert "81" not in "".join(shown) and "20 mg" not in "".join(shown)  # never on screen, even briefly
    shown.append(guard.flush())
    assert "".join(shown) == redact_doses(full)[0]
