"""1D ResNet for multi-label 12-lead ECG classification.

IMPORTANT: this exact class is also defined in notebooks/01_ecg_classifier_ptbxl.ipynb.
The notebook trains it on Colab and saves a checkpoint; this file rebuilds the
same network locally to load that checkpoint. If you change the architecture,
change it in BOTH places, or the saved weights will not load.

Input:  float tensor of shape (batch, 12 leads, 1000 samples)  (10 s at 100 Hz)
Output: raw logits of shape (batch, n_classes); apply sigmoid for probabilities.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock1d(nn.Module):
    """Two 1D convolutions with batch norm and a skip connection."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, kernel_size: int = 7, dropout: float = 0.2):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ECGResNet1d(nn.Module):
    """Small 1D ResNet: stem, 4 stages of 2 residual blocks, avg+max pooled head."""

    def __init__(
        self,
        n_leads: int = 12,
        n_classes: int = 6,
        widths: tuple[int, ...] = (64, 128, 192, 256),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, widths[0], kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(widths[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        blocks = []
        in_ch = widths[0]
        for i, w in enumerate(widths):
            blocks.append(ResidualBlock1d(in_ch, w, stride=1 if i == 0 else 2, dropout=dropout))
            blocks.append(ResidualBlock1d(w, w, stride=1, dropout=dropout))
            in_ch = w
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * widths[-1], n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.stem(x))
        pooled = torch.cat([F.adaptive_avg_pool1d(x, 1), F.adaptive_max_pool1d(x, 1)], dim=1).flatten(1)
        return self.head(pooled)
