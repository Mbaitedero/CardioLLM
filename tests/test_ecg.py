import io

import numpy as np
import pytest
import torch

from cardiollm.ecg import ECG_LABELS, ECGAnalyzer, ECGFormatError, ECGResNet1d, load_ecg_bytes, to_model_input


def test_model_output_shape():
    model = ECGResNet1d(n_classes=len(ECG_LABELS)).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 12, 1000))
    assert out.shape == (2, len(ECG_LABELS))


def test_preprocessing_resamples_and_transposes():
    sig_500hz = np.random.randn(5000, 12).astype(np.float32)  # 10 s at 500 Hz
    assert to_model_input(sig_500hz, 500).shape == (12, 1000)
    assert to_model_input(sig_500hz.T, 500).shape == (12, 1000)  # leads first also accepted


def test_preprocessing_pads_short_signals():
    x = to_model_input(np.ones((600, 12), dtype=np.float32), 100)
    assert x.shape == (12, 1000) and x[:, 600:].sum() == 0


def test_load_csv_with_header_and_npy():
    arr = np.random.randn(1000, 12).astype(np.float32)
    header = ",".join(["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"])
    csv = header + "\n" + "\n".join(",".join(f"{v:.4f}" for v in row) for row in arr)
    assert load_ecg_bytes(csv.encode(), "ecg.csv").shape == (1000, 12)
    buf = io.BytesIO()
    np.save(buf, arr)
    assert load_ecg_bytes(buf.getvalue(), "ecg.npy").shape == (1000, 12)


def test_bad_file_is_rejected():
    with pytest.raises(ECGFormatError):
        load_ecg_bytes(b"hello", "ecg.txt")
    with pytest.raises(ECGFormatError):
        load_ecg_bytes(b"1,2,3\n4,5,6", "ecg.csv")


def test_analyzer_loads_notebook_style_checkpoint(tmp_path):
    """Mimics exactly what notebook 01 saves, so a format change breaks this test."""
    model = ECGResNet1d(n_classes=len(ECG_LABELS))
    ckpt = {
        "state_dict": model.state_dict(),
        "classes": ECG_LABELS,
        "thresholds": [0.5] * len(ECG_LABELS),
        "mean": [0.0] * 12,
        "std": [1.0] * 12,
        "model_kwargs": {},
        "metrics": {"macro_auroc": 0.0},
    }
    path = tmp_path / "ecg.pt"
    torch.save(ckpt, path)
    findings = ECGAnalyzer(path).predict(np.random.randn(1000, 12).astype(np.float32), 100)
    assert set(findings.probabilities) == set(ECG_LABELS)
    assert isinstance(findings.summary, str) and findings.summary
