from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from .config import Config


def deterministic_mlp_params(cfg: Config) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return [(W1,b1), (W2,b2)] with deterministic small weights.

    Shapes:
      - W1: (width, input_dim)
      - b1: (width,)
      - W2: (output_dim, width)
      - b2: (output_dim,)
    """
    rs = np.random.RandomState(42)
    inp, hid, out = cfg.net.input_dim, cfg.net.width, cfg.net.output_dim
    W1 = rs.randn(hid, inp) * 0.1
    b1 = rs.randn(hid) * 0.01
    W2 = rs.randn(out, hid) * 0.1
    b2 = rs.randn(out) * 0.01
    return [(W1, b1), (W2, b2)]

