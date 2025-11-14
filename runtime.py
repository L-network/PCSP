from __future__ import annotations

from typing import List, Tuple
import numpy as np

from .config import Config
from .compile import lower_mlp, Layer
from .primitives import CommStats
from .abi import lin, trunc_exact, relu, sigmoid


def run_inference(cfg: Config, params: List[Tuple[np.ndarray, np.ndarray]], X: np.ndarray):
    """Offline/Online execution simulation with accounting.

    Args:
      cfg: configuration
      params: [(W1,b1), (W2,b2)]
      X: (N, input_dim)
    Returns: (y_pred, stats)
    """
    graph: List[Layer] = lower_mlp(cfg)
    stats = CommStats()

    # Online execution (plaintext compute + accounting)
    Z = X.astype(np.float64)
    pid = 0
    W1, b1 = params[0]
    W2, b2 = params[1]

    for layer in graph:
        if layer.kind == "Linear":
            if pid == 0:
                Z = lin(W1, Z, stats, cfg)
                Z = trunc_exact(Z, cfg.d)
                Z = Z + b1  # bias
            else:
                Z = lin(W2, Z, stats, cfg)
                Z = trunc_exact(Z, cfg.d)
                Z = Z + b2
            pid += 1
        elif layer.kind == "ReLU":
            Z = relu(Z, stats, cfg)
        elif layer.kind == "Sigmoid":
            Z = sigmoid(Z, stats, cfg)
        else:
            raise ValueError(f"Unknown layer kind: {layer.kind}")

    y_pred = Z.reshape(-1)
    return y_pred, stats

