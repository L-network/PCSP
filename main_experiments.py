from __future__ import annotations

"""
Main experiments (subset):
 - Stagewise (PCSP), write CSV
 - Optionally call baselines wrapper to collect baseline CSV
 - Summarize for paper tables
"""

import os
import csv
from typing import List

from .config import Config
from .datasets import load_pima_min
from .models import deterministic_mlp_params
from .runtime import run_inference
from .eval import _latency_ms


def run_stagewise_pcsp(cfg: Config) -> List[dict]:
    X, y = load_pima_min(); cfg.batch = X.shape[0]
    stages = ["linear", "linear+relu", "linear+relu+sigmoid"]
    rows = []
    for st in stages:
        cfg.net.stage = st
        params = deterministic_mlp_params(cfg)
        y_prob, stats = run_inference(cfg, params, X)
        rows.append({
            "proto": "PCSP", "stage": st, "width": cfg.net.width, "batch": cfg.batch,
            "rounds": stats.rounds, "bytes": stats.bytes, "latency_ms": _latency_ms(stats.rounds, stats.bytes, cfg)
        })
    return rows


def maybe_run_baselines(stage: str, batches: List[int], widths: List[int]) -> str:
    try:
        from . import baselines
    except Exception as e:
        return ""
    out_csv = os.path.join(os.path.dirname(__file__), "out", "baselines.csv")
    baselines.sweep_and_write(["ABY3", "SecureNN", "MPSPDZ"], stage, batches, widths, out_csv)
    return out_csv


def main():
    cfg = Config()
    rows = run_stagewise_pcsp(cfg)
    out_dir = os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "stagewise_pcsp.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote PCSP stagewise to {out_csv}")

    # Optional: run baselines quick sweep
    bcsv = maybe_run_baselines(stage="linear+relu+sigmoid", batches=[64, 128], widths=[16, 32])
    if bcsv:
        print(f"Also wrote baselines to {bcsv}")


if __name__ == "__main__":
    main()

