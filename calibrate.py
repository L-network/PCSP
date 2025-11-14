from __future__ import annotations

"""
Operator-constant calibration (Appendix C.1)

Reports (alpha, rho, sigma, Rdiv) and (alpha_b, rho_b, sigma_b, Bdiv_b)
by measuring rounds/bytes deltas on tiny synthetic tensors. Each value is
mean±std over 5 runs under current Config (d, ell, T, lut_cfg).
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict
import os

from .config import Config
from .primitives import CommStats
from .abi import lin, relu, sigmoid, div


N_RUNS = 5


@dataclass
class Consts:
    alpha: Tuple[float, float]
    rho: Tuple[float, float]
    sigma: Tuple[float, float]
    Rdiv: Tuple[float, float]
    alpha_b: Tuple[float, float]
    rho_b: Tuple[float, float]
    sigma_b: Tuple[float, float]
    Bdiv_b: Tuple[float, float]


def mean_std(arr):
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)


def calibrate(cfg: Config) -> Consts:
    # Use fixed small shapes for stability
    b, n, m = 64, cfg.net.input_dim, cfg.net.width
    out = cfg.net.output_dim
    X = np.zeros((b, n))
    W1 = np.zeros((m, n))
    W2 = np.zeros((out, m))

    # Linear: single call → delta rounds/bytes
    alpha_runs, alpha_b_runs = [], []
    for _ in range(N_RUNS):
        s0 = CommStats()
        s1 = CommStats()
        lin(W1, X, s1, cfg)
        dr = s1.rounds - s0.rounds
        db = s1.bytes - s0.bytes
        boundary = n * b + m * n
        alpha_runs.append(dr)
        alpha_b_runs.append(db / (cfg.s_bytes * boundary) if boundary else 0.0)

    # ReLU: on tensor (b,m)
    relu_runs, relu_b_runs = [], []
    XR = np.zeros((b, m))
    for _ in range(N_RUNS):
        s = CommStats()
        relu(XR, s, cfg)
        relu_runs.append(s.rounds)
        relu_b_runs.append(s.bytes / (XR.size) if XR.size else 0.0)

    # Div: elementwise with y=ones
    div_runs, div_b_runs = [], []
    XV = np.ones((b, m))
    for _ in range(N_RUNS):
        s = CommStats()
        div(XV, np.ones_like(XV), s, cfg)
        div_runs.append(s.rounds / cfg.T)
        div_b_runs.append(s.bytes / (cfg.T * XV.size) if XV.size else 0.0)

    # Sigmoid: on (b,out)
    sig_runs, sig_b_runs = [], []
    XS = np.zeros((b, out))
    for _ in range(N_RUNS):
        s = CommStats()
        sigmoid(XS, s, cfg)
        # rounds = sigma + 2*T*Rdiv → sigma = rounds - 2*T*Rdiv
        Rdiv_mean = np.mean(div_runs)
        sig_runs.append(s.rounds - 2 * cfg.T * Rdiv_mean)
        # bytes = (sigma_b + 2*T*Bdiv_b)*|x| → sigma_b = bytes/|x| - 2*T*Bdiv_b
        Bdiv_b_mean = np.mean(div_b_runs)
        sig_b_runs.append(s.bytes / XS.size - 2 * cfg.T * Bdiv_b_mean)

    alpha = mean_std(alpha_runs)
    rho = mean_std(relu_runs)
    Rdiv_c = mean_std(div_runs)
    sigma = mean_std(sig_runs)

    alpha_b = mean_std(alpha_b_runs)
    rho_b = mean_std(relu_b_runs)
    Bdiv_b = mean_std(div_b_runs)
    sigma_b = mean_std(sig_b_runs)

    return Consts(alpha, rho, sigma, Rdiv_c, alpha_b, rho_b, sigma_b, Bdiv_b)


def main():
    cfg = Config()
    consts = calibrate(cfg)
    # Print compact table
    def fmt(ms):
        m, s = ms
        return f"{m:.3f}±{s:.3f}"

    print("Operator-constant calibration (mean±std over 5 runs)")
    print(f"alpha     (rounds): {fmt(consts.alpha)}")
    print(f"rho       (rounds): {fmt(consts.rho)}")
    print(f"sigma     (rounds): {fmt(consts.sigma)}")
    print(f"Rdiv      (rounds): {fmt(consts.Rdiv)}")
    print(f"alpha_b (bytes/el): {fmt(consts.alpha_b)}")
    print(f"rho_b   (bytes/el): {fmt(consts.rho_b)}")
    print(f"sigma_b (bytes/el): {fmt(consts.sigma_b)}")
    print(f"Bdiv_b  (bytes/el): {fmt(consts.Bdiv_b)}")

    out_dir = os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "constants.csv"), "w") as f:
        f.write("name,mean,std\n")
        for name in [
            ("alpha", consts.alpha), ("rho", consts.rho), ("sigma", consts.sigma), ("Rdiv", consts.Rdiv),
            ("alpha_b", consts.alpha_b), ("rho_b", consts.rho_b), ("sigma_b", consts.sigma_b), ("Bdiv_b", consts.Bdiv_b)
        ]:
            f.write(f"{name[0]},{name[1][0]:.6f},{name[1][1]:.6f}\n")


if __name__ == "__main__":
    main()

