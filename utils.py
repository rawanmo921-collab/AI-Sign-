"""Shared utilities: reproducibility, device selection, and project paths."""

import os
import random

import numpy as np
import torch

SEED = 42
IMG_SIZE = 224
EMBEDDING_DIM = 256
BATCH_SIZE = 32
DIST_THRESHOLD = 0.5  # margin / 2, used to turn distance into a match/non-match prediction


def set_seed(seed: int = SEED) -> None:
    """Fix every source of randomness so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device


def get_project_root() -> str:
    """Resolve the project root from this file's location (root/src/utils.py).

    Anchoring on __file__ rather than os.getcwd() means paths stay correct no matter
    where the process was started from — repo root, notebooks/, or an IDE run config.
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ensure_project_dirs(root: str) -> dict:
    """Create (if missing) and return the standard project subfolders."""
    paths = {
        "data_raw": os.path.join(root, "data", "raw"),
        "data_processed": os.path.join(root, "data", "processed"),
        "data_splits": os.path.join(root, "data", "splits"),
        "models": os.path.join(root, "models"),
        "figures": os.path.join(root, "outputs", "figures"),
        "checkpoints": os.path.join(root, "outputs", "checkpoints"),
        "metrics": os.path.join(root, "outputs", "metrics"),
        "predictions": os.path.join(root, "outputs", "predictions"),
    }
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    return paths
