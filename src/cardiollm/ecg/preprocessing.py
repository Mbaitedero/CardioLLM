"""Load ECG files and turn them into the exact array shape the model expects.

Supported uploads
    .npy   numpy array, shape (samples, 12) or (12, samples)
    .csv   one row per sample, 12 columns (one per lead), header row optional

Values must be in millivolts (mV), like PTB-XL. Lead order must follow the
standard order: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from scipy.signal import resample

LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
TARGET_RATE = 100  # Hz, PTB-XL "records100"
TARGET_LEN = 1000  # samples, 10 seconds at 100 Hz


class ECGFormatError(ValueError):
    """Raised when an uploaded file cannot be read as a 12-lead ECG."""


def load_ecg_bytes(data: bytes, filename: str) -> np.ndarray:
    """Read an uploaded ECG file into a float array (samples, 12)."""
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".npy":
            arr = np.load(io.BytesIO(data), allow_pickle=False)
        elif suffix == ".csv":
            text = data.decode("utf-8")
            first = text.splitlines()[0] if text else ""
            has_header = any(c.isalpha() for c in first)
            arr = np.loadtxt(io.StringIO(text), delimiter=",", skiprows=1 if has_header else 0)
        else:
            raise ECGFormatError(f"Unsupported ECG file type '{suffix}'. Use .npy or .csv.")
    except ECGFormatError:
        raise
    except Exception as exc:  # numpy raises many different errors on bad files
        raise ECGFormatError(f"Could not read ECG file: {exc}") from exc
    return _ensure_samples_by_leads(np.asarray(arr, dtype=np.float32))


def _ensure_samples_by_leads(arr: np.ndarray) -> np.ndarray:
    if arr.ndim != 2:
        raise ECGFormatError(f"Expected a 2D array, got shape {arr.shape}.")
    if arr.shape[1] == 12:
        return arr
    if arr.shape[0] == 12:
        return arr.T
    raise ECGFormatError(f"Expected 12 leads, got shape {arr.shape}.")


def to_model_input(signal: np.ndarray, sampling_rate: int) -> np.ndarray:
    """Resample to 100 Hz, crop or pad to 10 s, and return shape (12, 1000).

    Normalisation (per-lead mean and std from the training set) is applied later
    by `ECGAnalyzer`, because those statistics live inside the model checkpoint.
    """
    sig = _ensure_samples_by_leads(np.asarray(signal, dtype=np.float32))
    if sampling_rate <= 0:
        raise ECGFormatError("sampling_rate must be positive.")
    if sampling_rate != TARGET_RATE:
        n_out = int(round(sig.shape[0] * TARGET_RATE / sampling_rate))
        sig = resample(sig, n_out, axis=0).astype(np.float32)
    if sig.shape[0] >= TARGET_LEN:  # centre crop
        start = (sig.shape[0] - TARGET_LEN) // 2
        sig = sig[start : start + TARGET_LEN]
    else:  # zero pad at the end
        sig = np.pad(sig, ((0, TARGET_LEN - sig.shape[0]), (0, 0)))
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    return sig.T.astype(np.float32)
