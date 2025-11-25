from __future__ import annotations

import os
import subprocess
import sys
import re
import csv
from typing import Dict, Any, List


# Relative script locations (we resolve them dynamically).
SCRIPT_PATHS = {
    "ABY3": [
        os.path.join("protocols", "ABY3", "run_inference.py"),
        os.path.join("pcsp", "protocols", "ABY3", "run_inference.py"),
    ],
    "SecureNN": [
        os.path.join("protocols", "SecureNN", "run_inference.py"),
        os.path.join("pcsp", "protocols", "SecureNN", "run_inference.py"),
    ],
    "MPSPDZ": [
        os.path.join("protocols", "MPSPDZ", "run_inference.py"),
        os.path.join("pcsp", "protocols", "MPSPDZ", "run_inference.py"),
    ],
    "Falcon": [
        os.path.join("protocols", "Falcon", "run_inference.py"),
        os.path.join("pcsp", "protocols", "Falcon", "run_inference.py"),
    ],
    "Swift": [
        os.path.join("protocols", "Swift", "run_inference.py"),
        os.path.join("pcsp", "protocols", "Swift", "run_inference.py"),
    ],
    "Cheetah": [
        os.path.join("protocols", "Cheetah", "run_inference.py"),
        os.path.join("pcsp", "protocols", "Cheetah", "run_inference.py"),
    ],
}


PATTERNS = {
    "rounds": re.compile(r"Rounds\s*[:=]\s*(\d+)", re.I),
    "bytes": re.compile(r"Bytes\s*[:=]\s*([0-9.]+)", re.I),
    "accuracy": re.compile(r"Accuracy.*[:=]\s*([0-9.]+)", re.I),
    "latency_ms": re.compile(r"Latency\(ms\)\s*[:=]\s*([0-9.]+)", re.I),
}


def _find_script(proto: str) -> str:
    if proto not in SCRIPT_PATHS:
        raise ValueError(f"Unknown baseline: {proto}")
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    for rel in SCRIPT_PATHS[proto]:
        cand = os.path.join(base, rel)
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"run_inference.py not found for {proto}. Tried: {SCRIPT_PATHS[proto]}")


def run_one(proto: str, stage: str, width: int, batch: int) -> Dict[str, Any]:
    script = _find_script(proto)
    cmd = [sys.executable, script, "--stage", stage, "--width", str(width), "--batch", str(batch)]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, universal_newlines=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Baseline command failed: {' '.join(cmd)}\nOutput:\n{e.output}")

    res: Dict[str, Any] = {"proto": proto, "stage": stage, "width": width, "batch": batch}
    for k, pat in PATTERNS.items():
        m = pat.search(out)
        if m:
            val = float(m.group(1)) if k != "rounds" else int(m.group(1))
            res[k] = val
    return res


def sweep_and_write(protos: List[str], stage: str, batches: List[int], widths: List[int], out_csv: str) -> None:
    rows: List[Dict[str, Any]] = []
    for proto in protos:
        for w in widths:
            for b in batches:
                try:
                    rows.append(run_one(proto, stage, w, b))
                except Exception as ex:
                    rows.append({"proto": proto, "stage": stage, "width": w, "batch": b, "error": str(ex)})

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        if rows:
            keys = sorted({k for r in rows for k in r.keys()})
            wtr = csv.DictWriter(f, fieldnames=keys)
            wtr.writeheader(); wtr.writerows(rows)


if __name__ == "__main__":
    # Example usage; adjust as needed
    stage = os.environ.get("PCSP_STAGE", "linear+relu+sigmoid")
    batches = [64, 128]
    widths = [16, 32]
    protos = ["ABY3", "SecureNN", "MPSPDZ", "Falcon", "Swift", "Cheetah"]
    out_csv = os.path.join(os.path.dirname(__file__), "out", "baselines.csv")
    sweep_and_write(protos, stage, batches, widths, out_csv)
