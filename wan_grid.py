from __future__ import annotations

"""
Appendix C.4: LAN↔WAN robustness grid (simulated).
We sweep RTT∈{5,10,20,50,100} ms, jitter∈{0,5} ms, loss∈{0,0.1%,1%} and
estimate latency via: E[lat] ≈ rounds*(RTT + jitter/2) + bytes*8/bw.
Packet loss is modeled as a multiplicative factor on the bytes term: 1/(1-loss).
Writes CSV and a heatmap figure of WAN/LAN latency ratio.
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt

from .config import Config
from .models import deterministic_mlp_params
from .runtime import run_inference


def latency_ms(rounds: int, bytes_sent: float, rtt_ms: float, bw_gbps: float, jitter_ms: float, loss: float) -> float:
    tx_ms = (bytes_sent * 8.0) / (bw_gbps * 1e9) * 1000.0
    # Expectation with uniform jitter in [0, jitter]
    jitter_term = jitter_ms * 0.5
    loss_factor = 1.0 / max(1e-6, (1.0 - loss))
    return rounds * (rtt_ms + jitter_term) + tx_ms * loss_factor


def main():
    cfg = Config()
    # Single reference run to get rounds/bytes
    from .datasets import load_pima_min
    from .invariants import compute_counts_and_boundaries, predict_rounds, predict_bytes
    X, y = load_pima_min()
    cfg.batch = X.shape[0]
    params = deterministic_mlp_params(cfg)
    y_prob, stats = run_inference(cfg, params, X)

    rtt_list = [5, 10, 20, 50, 100]
    jitter_list = [0, 5]
    loss_list = [0.0, 0.001, 0.01]

    lan_lat = latency_ms(stats.rounds, stats.bytes, rtt_ms=0.1, bw_gbps=cfg.link_profile.bw_gbps, jitter_ms=0.0, loss=0.0)

    rows = []
    for rtt in rtt_list:
        for jit in jitter_list:
            for loss in loss_list:
                lat = latency_ms(stats.rounds, stats.bytes, rtt, cfg.link_profile.bw_gbps, jit, loss)
                rows.append({
                    "RTT_ms": rtt, "jitter_ms": jit, "loss": loss,
                    "latency_ms": lat, "ratio_vs_LAN": lat / max(1e-6, lan_lat)
                })

    out_dir = os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "wan_grid.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # Heatmap by RTT (x) and loss (y) for jitter fixed at 0 and 5
    for jit in jitter_list:
        mat = np.zeros((len(loss_list), len(rtt_list)))
        for i, loss in enumerate(loss_list):
            for j, rtt in enumerate(rtt_list):
                lat = latency_ms(stats.rounds, stats.bytes, rtt, cfg.link_profile.bw_gbps, jit, loss)
                mat[i, j] = lat / max(1e-6, lan_lat)
        plt.figure(figsize=(6, 2.8))
        im = plt.imshow(mat, aspect='auto', origin='lower', cmap='viridis')
        plt.colorbar(im, label='WAN/LAN ratio')
        plt.xticks(range(len(rtt_list)), rtt_list); plt.yticks(range(len(loss_list)), loss_list)
        plt.xlabel('RTT (ms)'); plt.ylabel('loss');
        plt.title(f'WAN/LAN ratio (jitter={jit}ms)')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"wan_grid_j{jit}.png"), dpi=150)
        plt.close()

    print(f"Wrote WAN grid CSV and figures under {out_dir}")


if __name__ == "__main__":
    main()

