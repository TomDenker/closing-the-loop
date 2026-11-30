"""
baseline_predict.py - the baseline network AND the handover interface in one small file.

The Researcher hands the Examiner a folder with a file called predict.py (this file is copied there under
that name) and the trained weights next to it. The only thing the Examiner calls is

    predict(images)    images: uint8 array N x 28 x 28 x 3   ->   class probabilities, array N x 9

A Researcher's own model must offer exactly this function; how it works inside is its own business.
"""
import os

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
N_CLASSES = 9


class TinyNet(nn.Module):
    """Three conv blocks (conv - batchnorm - relu - pool), global average, one linear layer."""

    def __init__(self, width=32):
        super().__init__()
        layers, c_in = [], 3
        for c_out in (width, width * 2, width * 4):
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(c_in, N_CLASSES)

    def forward(self, x):
        return self.head(self.features(x))


def to_input(images_uint8):
    """uint8 N x H x W x 3 -> float N x 3 x H x W, scaled to about -2..2 (same as training)."""
    x = torch.from_numpy(np.ascontiguousarray(images_uint8)).permute(0, 3, 1, 2).contiguous().float() / 255.0
    return (x - 0.5) / 0.25


_MODEL = None


def predict(images):
    global _MODEL
    if _MODEL is None:
        state = torch.load(os.path.join(HERE, "weights.pt"), map_location="cpu", weights_only=True)
        _MODEL = TinyNet(state["width"])
        _MODEL.load_state_dict(state["weights"])
        _MODEL.eval()
    with torch.no_grad():
        return torch.softmax(_MODEL(to_input(images)), dim=1).numpy()
