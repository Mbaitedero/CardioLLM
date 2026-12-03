import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from cardiollm.risk import FEATURES, RiskModel, engineer_features, list_risk_factors, vitals_to_frame

VITALS = {
    "age": 62, "sex": "male", "height_cm": 175, "weight_kg": 95,
    "systolic_bp": 150, "diastolic_bp": 95, "cholesterol": "above_normal",
    "glucose": "normal", "smoker": True, "alcohol": False, "physically_active": False,
}


def test_vitals_to_frame_matches_feature_order():
    row = vitals_to_frame(VITALS)
    assert list(row.columns) == FEATURES
    assert row.loc[0, "gender"] == 2 and round(row.loc[0, "bmi"], 1) == 31.0


def test_risk_factors_are_listed():
    text = " ".join(list_risk_factors(VITALS))
    for word in ["hypertension", "obesity", "cholesterol", "smoking", "inactivity", "age"]:
        assert word in text


def test_risk_model_bundle_roundtrip(tmp_path):
    """Mimics the bundle saved by notebook 02."""
    rng = np.random.default_rng(0)
    n = 300
    raw = pd.DataFrame({
        "age_years": rng.uniform(30, 70, n), "gender": rng.integers(1, 3, n),
        "height": rng.uniform(150, 190, n), "weight": rng.uniform(50, 110, n),
        "ap_hi": rng.uniform(100, 180, n), "ap_lo": rng.uniform(60, 110, n),
        "cholesterol": rng.integers(1, 4, n), "gluc": rng.integers(1, 4, n),
        "smoke": rng.integers(0, 2, n), "alco": rng.integers(0, 2, n), "active": rng.integers(0, 2, n),
    })
    y = (raw["ap_hi"] > 140).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=20).fit(engineer_features(raw), y)
    path = tmp_path / "risk.joblib"
    joblib.dump({"pipeline": clf, "features": FEATURES, "metrics": {}}, path)
    r = RiskModel(path).predict(VITALS)
    assert 0.0 <= r.probability <= 1.0 and r.level in {"lower", "moderate", "higher"}
