from __future__ import annotations

import os
from typing import Tuple
import numpy as np


DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "pima_min.csv")


def load_pima_min() -> Tuple[np.ndarray, np.ndarray]:
    """Load a minimal 8-feature binary classification dataset.

    Returns X with shape (N, 8) and y with shape (N,).
    """
    data = np.genfromtxt(DATA_PATH, delimiter=",", names=True)
    # Expect columns f0..f7 and label
    cols = [f"f{i}" for i in range(8)]
    X = np.vstack([data[c] for c in cols]).T.astype(np.float64)
    y = data["label"].astype(np.float64)
    return X, y

