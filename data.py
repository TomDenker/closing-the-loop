"""
data.py - loads PathMNIST TRAINING and VALIDATION data. Nothing else.

IMPORTANT (the scientific point of this project): there is deliberately NO function
here that returns the test split. The test images come from a different hospital and
may be looked at exactly once, by final_test.py, after the search is over.
np.load() reads an .npz lazily, so the test arrays are never even read from disk here.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
# NOTE 2026-11-29: the 28 px file is now the train+validation-only research file (see FRAME.md)
FILES = {28: "research/pathmnist_trainval.npz", 64: "pathmnist_64.npz"}


def npz_path(resolution):
    path = os.path.join(DATA_DIR, FILES[resolution])
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing - see README 'Data' (resolution {resolution} needs this file)")
    return path


def load_train_val(resolution=28):
    """Return (x_train, y_train, x_val, y_val); x is uint8 N x H x W x 3, y is int N."""
    archive = np.load(npz_path(resolution))
    return (archive["train_images"], archive["train_labels"].ravel().astype(np.int64),
            archive["val_images"], archive["val_labels"].ravel().astype(np.int64))
