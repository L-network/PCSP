from __future__ import annotations

"""
Appendix C.7/C.8: Memory & preprocessing footprint (offline triples/masks).
We estimate sizes based on layer shapes:
  - Linear layer boundary: |E|=n*b, |F|=m*n
  - Offline triples per layer (A,B,C) scales with (m*n, n*b, m*b)
Writes CSV over batch/width grids.
"""

import os
import csv
from typing import List

from .config import Config
from .compile import lower_mlp


def estimate_offline_bytes(cfg: Config) -> int:
    # Count elements, then multiply by s_bytes
    graph = lower_mlp(cfg)
    b = cfg.batch
    total_elems = 0
    last_n = cfg.net.input_dim
    for layer in graph:
        if layer.kind == "Linear":
            m, n = layer.m, layer.n
            total_elems += (m * n) + (n * b) + (m * b)
            last_n = m
    return total_elems * cfg.s_bytes


def run_grid(batches: List[int], widths: List[int], cfg: Config):
    rows = []
    for w in widths:
        cfg.net.width = w
        for b in batches:
            cfg.batch = b
            off = estimate_offline_bytes(cfg)
            rows.append({"width": w, "batch": b, "offline_bytes": off})
    return rows


def main():
    cfg = Config()
    batches = [64, 128, 256, 512, 1000]
    widths = [16, 32, 64]
    rows = run_grid(batches, widths, cfg)
    out_dir = os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "memory_profile.csv"), "w", newline="") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote memory_profile.csv under {out_dir}")


if __name__ == "__main__":
    main()

