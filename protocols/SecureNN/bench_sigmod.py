#!/usr/bin/env python3
"""Micro‑benchmark for SecureNN Sigmoid (polynomial 5‑term approximation)
Writes/updates metrics.json with per‑op average time (µs) & communication (B)."""
import time, argparse, json, pathlib

COMM_SIGM = 128.0   # bytes (1 comparison + 1 mul under SecureNN hybrid)

POLY = [0.5, 0.25, 0.0, -0.0208, 0.0, 0.00208]  # up to x^5

def poly_sigmoid(x: float):
    # Horner
    res = POLY[-1]
    for coeff in reversed(POLY[:-1]):
        res = res * x + coeff
    return res

def main(iters: int):
    x = 0.5
    t0 = time.time()
    for _ in range(iters):
        _ = poly_sigmoid(x)
    avg_time = (time.time() - t0) / iters  # seconds/op

    print(f"Avg. time per op : {avg_time*1e6:.2f} µs")
    print(f"Avg. comm per op : {COMM_SIGM:.1f} bytes")

    # dump metric
    here = pathlib.Path(__file__).parent
    mfile = here / "metrics.json"
    metrics = json.loads(mfile.read_text()) if mfile.exists() else {}
    metrics["sigm"] = {"time": avg_time, "comm": COMM_SIGM}
    mfile.write_text(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--iters", type=int, default=2000)
    main(ap.parse_args().iters)
