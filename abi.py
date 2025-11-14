from __future__ import annotations

from typing import Tuple
import numpy as np

from .primitives import CommStats, num_elems
from .config import PlatformConsts, Config


def _bytes_with_overhead(base: float, cfg: Config) -> float:
    pc = cfg.platform_consts
    return base * (pc.mac_factor if pc.mac_on else 1.0)


def lin(W: np.ndarray, X: np.ndarray, stats: CommStats, cfg: Config) -> np.ndarray:
    """Batched linear layer using boundary-based accounting.

    Shapes:
      - X: (b, n)
      - W: (m, n)
      - returns Z: (b, m)
    Accounting:
      - rounds += alpha
      - bytes  += s * alpha_b * (|E| + |F|) where |E|=n*b, |F|=m*n
    """
    assert X.ndim == 2 and W.ndim == 2
    b, n = X.shape
    m, n_w = W.shape
    assert n == n_w

    Z = X @ W.T  # (b, m)

    s = cfg.s_bytes
    pc: PlatformConsts = cfg.platform_consts
    boundary = n * b + m * n
    stats.add("lin", rounds=pc.alpha, bytes_sent=_bytes_with_overhead(s * pc.alpha_b * boundary, cfg))
    return Z


def trunc_exact(T_: np.ndarray, d: int) -> np.ndarray:
    """ABY3-style exact truncation (simulated as no-op on floats).
    For fixed-point ints, would correct carries; here we keep float.
    """
    return T_


def relu(x: np.ndarray, stats: CommStats, cfg: Config) -> np.ndarray:
    pc = cfg.platform_consts
    y = np.maximum(x, 0)
    stats.add("relu", rounds=pc.rho, bytes_sent=_bytes_with_overhead(pc.rho_b * num_elems(x), cfg))
    return y


def div(x: np.ndarray, y: np.ndarray, stats: CommStats, cfg: Config) -> np.ndarray:
    pc = cfg.platform_consts
    T = cfg.T
    z = x / (y + 1e-8)
    stats.add("div", rounds=pc.Rdiv * T, bytes_sent=_bytes_with_overhead(pc.Bdiv_b * T * num_elems(x), cfg))
    return z


def sigmoid(x: np.ndarray, stats: CommStats, cfg: Config) -> np.ndarray:
    pc = cfg.platform_consts
    T = cfg.T
    y = 1.0 / (1.0 + np.exp(-x))
    stats.add("sigmoid", rounds=pc.sigma + 2 * T * pc.Rdiv,
              bytes_sent=_bytes_with_overhead((pc.sigma_b + 2 * T * pc.Bdiv_b) * num_elems(x), cfg))
    return y
