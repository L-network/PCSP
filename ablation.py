from __future__ import annotations

"""
Appendix C.6–C.7: Ablations for MAC/audit overhead and nonlinearity/truncation.
Runs a base config and then toggles:
  - MAC on/off (bytes change, rounds unchanged)
  - Baseline-like nonlinearities (inflate rho/sigma and per-elem bytes)
Reports a small CSV of deltas.
"""

import os
import csv
import copy
import numpy as np

from .config import Config, PlatformConsts
from .datasets import load_pima_min
from .models import deterministic_mlp_params
from .runtime import run_inference
from .eval import _latency_ms


def run_cfg(cfg: Config):
    X, y = load_pima_min(); cfg.batch = X.shape[0]
    params = deterministic_mlp_params(cfg)
    y_prob, stats = run_inference(cfg, params, X)
    lat = _latency_ms(stats.rounds, stats.bytes, cfg)
    return stats.rounds, stats.bytes, lat


def main():
    base = Config()
    r0, b0, l0 = run_cfg(base)

    # MAC on
    mac = copy.deepcopy(base)
    mac.platform_consts.mac_on = True
    r_mac, b_mac, l_mac = run_cfg(mac)

    # Baseline-like nonlinearities: inflate rho/sigma and per-elem bytes
    bl = copy.deepcopy(base)
    bl.platform_consts.rho = base.platform_consts.rho + 2
    bl.platform_consts.sigma = base.platform_consts.sigma + 4
    bl.platform_consts.rho_b = base.platform_consts.rho_b * 2.0
    bl.platform_consts.sigma_b = base.platform_consts.sigma_b * 2.0
    r_bl, b_bl, l_bl = run_cfg(bl)

    rows = [
        {"case": "base", "rounds": r0, "bytes": b0, "latency_ms": l0},
        {"case": "mac_on", "rounds": r_mac, "bytes": b_mac, "latency_ms": l_mac,
         "d_bytes": b_mac - b0, "d_latency_ms": l_mac - l0},
        {"case": "baseline_nl", "rounds": r_bl, "bytes": b_bl, "latency_ms": l_bl,
         "d_rounds": r_bl - r0, "d_bytes": b_bl - b0, "d_latency_ms": l_bl - l0},
    ]

    out_dir = os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ablations.csv"), "w", newline="") as f:
        keys = sorted({k for r in rows for k in r.keys()})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(f"Wrote ablations under {out_dir}")


if __name__ == "__main__":
    main()

