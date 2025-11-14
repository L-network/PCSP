from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .config import Config


@dataclass
class Layer:
    kind: str  # 'Linear', 'ReLU', 'Sigmoid'
    id: int
    m: int
    n: int


def lower_mlp(cfg: Config) -> List[Layer]:
    """Lower an MLP (8 -> width -> 1) into ABI layers with activations per stage."""
    layers: List[Layer] = []
    inp, hid, out = cfg.net.input_dim, cfg.net.width, cfg.net.output_dim

    lid = 0
    layers.append(Layer("Linear", lid, m=hid, n=inp)); lid += 1
    if cfg.net.stage in ("linear+relu", "linear+relu+sigmoid"):
        layers.append(Layer("ReLU", lid, m=hid, n=hid)); lid += 1
    layers.append(Layer("Linear", lid, m=out, n=hid)); lid += 1
    if cfg.net.stage == "linear+relu+sigmoid":
        layers.append(Layer("Sigmoid", lid, m=out, n=out)); lid += 1
    return layers

