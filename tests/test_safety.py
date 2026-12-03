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
