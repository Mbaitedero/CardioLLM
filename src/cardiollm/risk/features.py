"""Feature engineering for the cardiovascular risk model.

IMPORTANT: `engineer_features` is also copied into notebooks/02_cardio_risk_model.ipynb.
Training (notebook) and inference (this file) must build features the same way.

Training data: Kaggle "Cardiovascular Disease dataset" (cardio_train.csv, about 70,000 rows).
Codes used by that dataset:
    gender       1 = women, 2 = men
    cholesterol  1 = normal, 2 = above normal, 3 = well above normal
    gluc         1 = normal, 2 = above normal, 3 = well above normal
    smoke, alco, active   0 / 1
"""

from __future__ import annotations

import pandas as pd

BASE_COLUMNS = ["age_years", "gender", "height", "weight", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"]
FEATURES = BASE_COLUMNS + ["bmi", "pulse_pressure"]

LEVEL_CODES = {"normal": 1, "above_normal": 2, "well_above_normal": 3}
SEX_CODES = {"female": 1, "male": 2}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add BMI and pulse pressure, return columns in the exact model order."""
    out = df.copy()
    out["bmi"] = out["weight"] / (out["height"] / 100.0) ** 2
    out["pulse_pressure"] = out["ap_hi"] - out["ap_lo"]
    return out[FEATURES]


def vitals_to_frame(v: dict) -> pd.DataFrame:
    """Convert the API's patient vitals (see api/schemas.py) into one model row."""
    row = {
        "age_years": float(v["age"]),
        "gender": SEX_CODES[v["sex"]],
        "height": float(v["height_cm"]),
        "weight": float(v["weight_kg"]),
        "ap_hi": float(v["systolic_bp"]),
        "ap_lo": float(v["diastolic_bp"]),
        "cholesterol": LEVEL_CODES[v.get("cholesterol", "normal")],
        "gluc": LEVEL_CODES[v.get("glucose", "normal")],
        "smoke": int(bool(v.get("smoker", False))),
        "alco": int(bool(v.get("alcohol", False))),
        "active": int(bool(v.get("physically_active", True))),
    }
    return engineer_features(pd.DataFrame([row]))
