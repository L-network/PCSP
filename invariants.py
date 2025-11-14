from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from .config import Config, PlatformConsts
from .compile import lower_mlp, Layer


@dataclass
class Counts:
    Llin: int
    Nrelu: int
    Nsig: int
    Next_div: int = 0


def compute_counts_and_boundaries(cfg: Config) -> Tuple[Counts, List[int], int, int]:
    """Return counts, per-linear boundaries, relu_elems, sig_elems.

    boundaries[t] = |E_t| + |F_t|, where |E|=n*b, |F|=m*n for linear layer t.
    relu_elems = sum |x| over ReLU activations.
    sig_elems  = sum |x| over Sigmoid activations.
    """
    graph: List[Layer] = lower_mlp(cfg)
    b = cfg.batch

    boundaries: List[int] = []
    Llin = Nrelu = Nsig = 0
    relu_elems = 0
    sig_elems = 0

    # Track last linear output shape to size activations
    last_m = None
    for layer in graph:
        if layer.kind == "Linear":
            # boundary = n*b + m*n
            boundaries.append(layer.n * b + layer.m * layer.n)
            last_m = layer.m
            Llin += 1
        elif layer.kind == "ReLU":
            # |x| = b * width (last_m)
            relu_elems += b * (last_m if last_m is not None else 0)
            Nrelu += 1
        elif layer.kind == "Sigmoid":
            # |x| = b * out_dim (last_m)
            sig_elems += b * (last_m if last_m is not None else 0)
            Nsig += 1

    return Counts(Llin, Nrelu, Nsig, 0), boundaries, relu_elems, sig_elems


def predict_rounds(cfg: Config, counts: Counts) -> int:
    pc: PlatformConsts = cfg.platform_consts
    return (
        pc.alpha * counts.Llin
        + pc.rho * counts.Nrelu
        + pc.sigma * counts.Nsig
        + pc.Rdiv * cfg.T * (2 * counts.Nsig + counts.Next_div)
        + pc.R0
    )


def predict_bytes(cfg: Config, boundaries: List[int], relu_elems: int, sig_elems: int) -> float:
    pc: PlatformConsts = cfg.platform_consts
    s = cfg.s_bytes
    term_lin = s * pc.alpha_b * sum(boundaries)
    term_relu = pc.rho_b * relu_elems
    term_sig = (pc.sigma_b + 2 * cfg.T * pc.Bdiv_b) * sig_elems
    term_div = 0.0  # no external Div in this MLP
    return term_lin + term_relu + term_sig + term_div + pc.B0

