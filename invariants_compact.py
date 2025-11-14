from __future__ import annotations

"""
Appendix C.2–C.3: Invariant validation and prediction vs. measurement.
Produces a CSV with boundary size, rounds (meas), bytes (meas), and predictions.
Optionally generates a compact figure.
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt

from .config import Config
from .models import deterministic_mlp_params
from .runtime import run_inference
from .invariants import compute_counts_and_boundaries, predict_rounds, predict_bytes


def run_grid(cfg: Config, batches, widths, stage: str):
    cfg.net.stage = stage
    inp = cfg.net.input_dim

    rows = []
    for w in widths:
        cfg.net.width = w
        for b in batches:
            cfg.batch = b
            X = np.zeros((b, inp), dtype=np.float64)
            params = deterministic_mlp_params(cfg)
            y_prob, stats = run_inference(cfg, params, X)
            counts, boundaries, relu_elems, sig_elems = compute_counts_and_boundaries(cfg)
            R_pred = predict_rounds(cfg, counts)
            B_pred = predict_bytes(cfg, boundaries, relu_elems, sig_elems)
            boundary_sum = sum(boundaries)
            rows.append({
                "width": w,
                "batch": b,
                "boundary": boundary_sum,
                "rounds": stats.rounds,
                "bytes": stats.bytes,
                "rounds_pred": R_pred,
                "bytes_pred": B_pred,
            })
    return rows


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        keys = list(rows[0].keys())
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def plot_compact(rows, out_png):
    # Left: Rounds vs boundary (flat lines per width)
    # Right: Pred vs Meas (bytes)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axL, axR = axes

    # Left
    by_w = {}
    for r in rows:
        by_w.setdefault(r["width"], []).append(r)
    for w, pts in sorted(by_w.items()):
        pts = sorted(pts, key=lambda x: x["boundary"]) 
        axL.plot([p["boundary"] for p in pts], [p["rounds"] for p in pts], marker='o', label=f"w={w}")
    axL.set_xlabel("Boundary size Σ(|E|+|F|)")
    axL.set_ylabel("Rounds (measured)")
    axL.set_title("Rounds vs boundary (flat)")
    axL.grid(True, alpha=0.3); axL.legend()

    # Right (bytes)
    axR.scatter([r["bytes_pred"] for r in rows], [r["bytes"] for r in rows], c='C1', s=20)
    lims = [min(min(r["bytes_pred"] for r in rows), min(r["bytes"] for r in rows)),
            max(max(r["bytes_pred"] for r in rows), max(r["bytes"] for r in rows))]
    axR.plot(lims, lims, 'k--', linewidth=1)
    axR.set_xlabel("Predicted bytes")
    axR.set_ylabel("Measured bytes")
    axR.set_title("Pred vs Meas (bytes)")
    axR.grid(True, alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    cfg = Config()
    batches = [64, 128, 256, 512, 1000]
    widths = [16, 32, 64]
    rows = run_grid(cfg, batches, widths, stage="linear+relu+sigmoid")
    out_dir = os.path.join(os.path.dirname(__file__), "out")
    write_csv(rows, os.path.join(out_dir, "invariants_compact.csv"))
    plot_compact(rows, os.path.join(out_dir, "invariants_compact.png"))
    print(f"Wrote CSV and figure under {out_dir}")


if __name__ == "__main__":
    main()

