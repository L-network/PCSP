from __future__ import annotations

import argparse
import os
import csv
import numpy as np

from .config import Config
from .datasets import load_pima_min
from .models import deterministic_mlp_params
from .runtime import run_inference
from .invariants import compute_counts_and_boundaries, predict_rounds, predict_bytes


def accuracy(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5) -> float:
    y_hat = (y_prob >= thr).astype(np.int32)
    return float((y_hat == y_true.astype(np.int32)).mean())


def _latency_ms(rounds: int, bytes_sent: float, cfg: Config) -> float:
    lp = cfg.link_profile
    # bytes -> bits, Gbps -> bits/sec, then to ms
    tx_ms = (bytes_sent * 8.0) / (lp.bw_gbps * 1e9) * 1000.0
    return rounds * lp.RTT_ms + tx_ms


def run_quickstart(cfg: Config) -> None:
    X, y = load_pima_min()
    cfg.batch = X.shape[0]
    params = deterministic_mlp_params(cfg)
    y_prob, stats = run_inference(cfg, params, X)

    counts, boundaries, relu_elems, sig_elems = compute_counts_and_boundaries(cfg)
    R_pred = predict_rounds(cfg, counts)
    B_pred = predict_bytes(cfg, boundaries, relu_elems, sig_elems)

    acc = accuracy(y, y_prob, 0.5)

    lat = _latency_ms(stats.rounds, stats.bytes, cfg)
    print("PCSP Quickstart Results")
    print(f"Samples: {len(y)} | Stage: {cfg.net.stage} | Width: {cfg.net.width}")
    print(f"Rounds: {stats.rounds} (pred={R_pred})")
    print(f"Bytes:  {stats.bytes:.1f} (pred={B_pred:.1f})")
    print(f"Latency(ms): {lat:.3f} (RTT={cfg.link_profile.RTT_ms}ms, bw={cfg.link_profile.bw_gbps}Gbps)")
    print(f"Accuracy (thr=0.5): {acc:.3f}")


def run_stagewise(cfg: Config) -> None:
    stages = ["linear", "linear+relu", "linear+relu+sigmoid"]
    print("Stagewise Evaluation")
    for st in stages:
        cfg.net.stage = st
        run_quickstart(cfg)


def run_scaling(cfg: Config, batches: str, widths: str) -> None:
    out_dir = os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "scaling.csv")

    # parse lists
    b_list = [int(x) for x in batches.split(",")] if batches else [64, 128, 256, 512, 1000]
    w_list = [int(x) for x in widths.split(",")] if widths else [16, 32, 64]

    # synthetic inputs (no accuracy computed in scaling runs)
    inp = cfg.net.input_dim

    rows = []
    for w in w_list:
        cfg.net.width = w
        for b in b_list:
            cfg.batch = b
            X = np.zeros((b, inp), dtype=np.float64)
            params = deterministic_mlp_params(cfg)
            y_prob, stats = run_inference(cfg, params, X)
            counts, boundaries, relu_elems, sig_elems = compute_counts_and_boundaries(cfg)
            R_pred = predict_rounds(cfg, counts)
            B_pred = predict_bytes(cfg, boundaries, relu_elems, sig_elems)
            lat = _latency_ms(stats.rounds, stats.bytes, cfg)
            rows.append({
                "stage": cfg.net.stage,
                "width": w,
                "batch": b,
                "rounds": stats.rounds,
                "bytes": stats.bytes,
                "latency_ms": lat,
                "rounds_pred": R_pred,
                "bytes_pred": B_pred,
            })

    with open(out_csv, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader(); wtr.writerows(rows)

    print(f"Scaling results written to {out_csv}")


def main() -> None:
    ap = argparse.ArgumentParser(description="PCSP minimal evaluation")
    ap.add_argument("--scenario", default="quickstart",
                    choices=["quickstart", "stagewise", "scaling"],
                    help="Evaluation scenario")
    ap.add_argument("--stage", default=None,
                    help="Override stage: linear|linear+relu|linear+relu+sigmoid")
    ap.add_argument("--width", type=int, default=None, help="Hidden width (16/32/64)")
    ap.add_argument("--batches", default=None, help="Comma list for scaling, e.g. 64,128,256")
    ap.add_argument("--widths", default=None, help="Comma list for scaling, e.g. 16,32,64")
    args = ap.parse_args()

    cfg = Config()
    if args.stage:
        cfg.net.stage = args.stage
    if args.width:
        cfg.net.width = args.width

    if args.scenario == "quickstart":
        run_quickstart(cfg)
    elif args.scenario == "stagewise":
        run_stagewise(cfg)
    elif args.scenario == "scaling":
        # fix stage to full pipeline for scaling by default
        if not args.stage:
            cfg.net.stage = "linear+relu+sigmoid"
        run_scaling(cfg, args.batches, args.widths)


if __name__ == "__main__":
    main()
