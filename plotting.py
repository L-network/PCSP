from __future__ import annotations

import os
import csv
from collections import defaultdict

import matplotlib.pyplot as plt


def plot_scaling(csv_path: str, out_dir: str) -> None:
    with open(csv_path, "r") as f:
        rows = list(csv.DictReader(f))

    # group by width
    by_width = defaultdict(list)
    for r in rows:
        by_width[int(r["width"])].append({
            "batch": int(r["batch"]),
            "bytes": float(r["bytes"]),
            "latency_ms": float(r.get("latency_ms", 0.0)),
            "rounds": int(r["rounds"]),
        })

    os.makedirs(out_dir, exist_ok=True)

    # Bytes vs batch
    plt.figure(figsize=(6,4))
    for w, pts in sorted(by_width.items()):
        pts = sorted(pts, key=lambda x: x["batch"]) 
        plt.plot([p["batch"] for p in pts], [p["bytes"] for p in pts], marker='o', label=f"width={w}")
    plt.xlabel("batch")
    plt.ylabel("bytes")
    plt.title("PCSP scaling: communication vs batch")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "comm_scaling.png"), dpi=150)
    plt.close()

    # Latency vs batch
    plt.figure(figsize=(6,4))
    for w, pts in sorted(by_width.items()):
        pts = sorted(pts, key=lambda x: x["batch"]) 
        plt.plot([p["batch"] for p in pts], [p["latency_ms"] for p in pts], marker='o', label=f"width={w}")
    plt.xlabel("batch")
    plt.ylabel("latency (ms)")
    plt.title("PCSP scaling: latency vs batch")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lat_scaling.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    base = os.path.dirname(__file__)
    csv_path = os.path.join(base, "out", "scaling.csv")
    out_dir = os.path.join(base, "out")
    plot_scaling(csv_path, out_dir)

