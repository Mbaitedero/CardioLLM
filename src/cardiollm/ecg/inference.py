"""Run the trained ECG classifier and turn its output into findings for the LLM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .labels import ECG_LABEL_DESCRIPTIONS
from .model import ECGResNet1d
from .preprocessing import to_model_input


@dataclass
class ECGFindings:
    probabilities: dict[str, float]  # label -> probability (0..1)
    positive_labels: list[str]  # labels above their tuned threshold
    summary: str  # one paragraph, written for the LLM prompt

    def to_dict(self) -> dict:
        return asdict(self)


class ECGAnalyzer:
    """Loads the checkpoint saved by notebook 01 and predicts on one ECG.

    The checkpoint is a dict with keys:
        state_dict, classes, thresholds, mean, std, model_kwargs, metrics
    """

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu"):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        self.classes: list[str] = list(ckpt["classes"])
        self.thresholds = np.asarray(ckpt.get("thresholds", [0.5] * len(self.classes)), dtype=np.float32)
        self.mean = np.asarray(ckpt["mean"], dtype=np.float32).reshape(12, 1)
        self.std = np.asarray(ckpt["std"], dtype=np.float32).reshape(12, 1)
        self.metrics = ckpt.get("metrics", {})
        self.device = device
        self.model = ECGResNet1d(n_classes=len(self.classes), **ckpt.get("model_kwargs", {}))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()

    @torch.no_grad()
    def predict(self, signal: np.ndarray, sampling_rate: int = 100) -> ECGFindings:
        x = to_model_input(signal, sampling_rate)
        x = (x - self.mean) / (self.std + 1e-8)
        logits = self.model(torch.from_numpy(x).unsqueeze(0).to(self.device))
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        probabilities = {c: round(float(p), 3) for c, p in zip(self.classes, probs)}
        positive = [c for c, p, t in zip(self.classes, probs, self.thresholds) if p >= t]
        return ECGFindings(probabilities, positive, _summarise(probabilities, positive))


def _summarise(probabilities: dict[str, float], positive: list[str]) -> str:
    if not positive:
        top = max(probabilities, key=probabilities.get)
        return (
            "The ECG model found no label above its decision threshold "
            f"(highest: {top} at {probabilities[top]:.0%}). The result is inconclusive."
        )
    parts = [f"{lab} ({probabilities[lab]:.0%}): {ECG_LABEL_DESCRIPTIONS.get(lab, lab)}" for lab in positive]
    text = "The ECG model flagged: " + " | ".join(parts)
    if "NORM" in positive and len(positive) > 1:
        text += " Note: 'normal' was flagged together with abnormal labels, so the reading is uncertain."
    return text
