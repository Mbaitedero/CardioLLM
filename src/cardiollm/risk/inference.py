"""Score a patient's cardiovascular risk from vitals and lifestyle answers.

Honest framing (repeat this in the report): the model is trained on a dataset
where about half of the people have cardiovascular disease, so its output is a
dataset-relative likelihood score, not a calibrated 10-year risk like SCORE2 or
the Framingham score. We therefore report a coarse level plus the concrete risk
factors we can see, which is more useful and less misleading for a patient.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib

from .features import vitals_to_frame

LEVELS = [(0.35, "lower"), (0.65, "moderate"), (1.01, "higher")]


@dataclass
class RiskFindings:
    probability: float
    level: str
    risk_factors: list[str]
    summary: str

    def to_dict(self) -> dict:
        return asdict(self)


def list_risk_factors(v: dict) -> list[str]:
    """Transparent, rule based list of risk factors present in the vitals."""
    factors = []
    sbp, dbp = v["systolic_bp"], v["diastolic_bp"]
    if sbp >= 140 or dbp >= 90:
        factors.append(f"blood pressure {sbp}/{dbp} mmHg is in the hypertension range (140/90 or above)")
    elif sbp >= 130 or dbp >= 80:
        factors.append(f"blood pressure {sbp}/{dbp} mmHg is above the optimal range")
    bmi = v["weight_kg"] / (v["height_cm"] / 100) ** 2
    if bmi >= 30:
        factors.append(f"BMI {bmi:.1f} is in the obesity range")
    elif bmi >= 25:
        factors.append(f"BMI {bmi:.1f} is in the overweight range")
    if v.get("cholesterol", "normal") != "normal":
        factors.append("cholesterol is " + v["cholesterol"].replace("_", " "))
    if v.get("glucose", "normal") != "normal":
        factors.append("blood glucose is " + v["glucose"].replace("_", " "))
    if v.get("smoker"):
        factors.append("smoking")
    if v.get("alcohol"):
        factors.append("regular alcohol intake")
    if not v.get("physically_active", True):
        factors.append("physical inactivity")
    if v["age"] >= 55:
        factors.append(f"age {v['age']} (age is a non-modifiable risk factor)")
    return factors


def describe_vitals(v: dict) -> str:
    """The values the user entered, so the language model does not ask for them again."""
    bmi = v["weight_kg"] / (v["height_cm"] / 100) ** 2
    yes_no = lambda x: "yes" if x else "no"
    return (
        f"age {v['age']}, sex {v.get('sex', 'not given')}, blood pressure {v['systolic_bp']}/{v['diastolic_bp']} mmHg, "
        f"height {v['height_cm']} cm, weight {v['weight_kg']} kg (BMI {bmi:.1f}), "
        f"cholesterol {v.get('cholesterol', 'normal').replace('_', ' ')}, glucose {v.get('glucose', 'normal').replace('_', ' ')}, "
        f"smoker {yes_no(v.get('smoker'))}, regular alcohol {yes_no(v.get('alcohol'))}, "
        f"physically active {yes_no(v.get('physically_active', True))}"
    )


class RiskModel:
    """Loads the joblib bundle saved by notebook 02."""

    def __init__(self, path: str | Path):
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.metrics = bundle.get("metrics", {})

    def predict(self, vitals: dict) -> RiskFindings:
        prob = float(self.pipeline.predict_proba(vitals_to_frame(vitals))[0, 1])
        level = next(name for cut, name in LEVELS if prob < cut)
        factors = list_risk_factors(vitals)
        summary = (
            f"Vitals entered by the user: {describe_vitals(vitals)}. "
            f"Risk model score: {prob:.0%} (level: {level}). Meaning: the model's estimated probability that a person "
            "with these values has cardiovascular disease, learned from a dataset where about half the people had it. "
            "It is not a 10-year risk and not a percentile or ranking against other people. "
            + ("Risk factors present: " + "; ".join(factors) + "." if factors else "No major risk factors were reported.")
        )
        return RiskFindings(round(prob, 3), level, factors, summary)
