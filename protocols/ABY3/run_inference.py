#!/usr/bin/env python3
"""
run_inference.py – Auto-bench & simulate one-pass inference cost

Usage:
    python run_inference.py 8 16 1 --iters 100 [--csv results.csv]

This script will:
  1) For each op in {add,mul,div,relu,sigm}, look for bench_<op>.py in its own dir.
     • If found, run it with --iters BENCH_ITERS (default 2000) to get avg time & comm.
     • Else, use a small built-in default.
  2) Count ops for an MLP of sizes [in,h1,...,out]:
     – Dense: mul=in*out, add=out
     – Hidden‐layer ReLU: relu=out
     – Final‐layer Sigmoid: sigm=out, div=out
  3) Aggregate total_time (s) and total_comm (bytes) = avg_op * count * passes
  4) Print both a “new” human summary and the “old” Total time/communication lines
     so that an external compare script can grep them.
"""

import argparse, subprocess, sys, pathlib, re, csv
from typing import Dict, Tuple

# ─── Configuration ─────────────────────────────────────────────
BENCH_DIR = pathlib.Path(__file__).parent
BENCH_ITERS = 2000

# in seconds & bytes if bench script missing
# Default per-op (time_s, comm_bytes) for ABY3 if bench_<op>.py missing
DEFAULT = {
    "add":  (1e-6,    0.0),    # 本地加法
    "mul":  (5e-6,  128.0),    # 内置乘法 (+1 rt)
    "div":  (8e-6,  128.0),    # 1–2 轮，取 1 轮成本
    "relu": (12.5e-6,320.0),   # 2–3 rt，平均 2.5×128 B
    "sigm": (20e-6,512.0),     # 4×SM
}
OPS = ["add","mul","div","relu","sigm"]

# ─── Helper: run bench_<op>.py and parse its output  ───────────
def bench_op(op: str) -> Tuple[float,float]:
    script = BENCH_DIR / f"bench_{op}.py"
    if not script.exists():
        return DEFAULT[op]
    # run bench script
    proc = subprocess.run(
        [sys.executable, str(script), "--iters", str(BENCH_ITERS)],
        capture_output=True, text=True, check=True
    )
    out = proc.stdout
    # parse time (supports µs/us or ms)
    m = re.search(r"Avg(?:\. time.*?:)?\s*([0-9.]+)\s*([µu]?s|ms)", out)
    n = re.search(r"Avg(?:\. comm.*?:)?\s*([0-9.]+)\s*bytes", out)
    if not (m and n):
        # fallback
        return DEFAULT[op]
    val, unit = float(m.group(1)), m.group(2)
    # convert to seconds
    if unit in ("µs","us"):
        t = val * 1e-6
    else:
        t = val * 1e-3
    c = float(n.group(1))
    return t, c

# ─── Count ops for a simple MLP with ReLU hidden + Sigmoid final ────
def count_ops(layers):
    cnt = {op:0 for op in OPS}
    for i in range(len(layers)-1):
        inp, out = layers[i], layers[i+1]
        cnt["mul"] += inp*out
        cnt["add"] += out
        if i < len(layers)-2:
            cnt["relu"] += out
        else:
            cnt["sigm"] += out
            cnt["div"]  += out
    return cnt

# ─── Main ─────────────────────────────────────────────────────────
if __name__=="__main__":
    p = argparse.ArgumentParser("Auto-bench & simulate inference cost")
    p.add_argument("layer", nargs="+", type=int, help="e.g. 8 16 1")
    p.add_argument("-i","--iters", type=int, default=1, help="repetitions")
    p.add_argument("--csv", metavar="FILE", help="append CSV row")
    args = p.parse_args()

    # 1) Gather per-op metrics
    perf: Dict[str,Tuple[float,float]] = {}
    for op in OPS:
        perf[op] = bench_op(op)

    # 2) Count ops
    ops = count_ops(args.layer)

    # 3) Aggregate
    total_t = total_c = 0.0
    for op, cnt in ops.items():
        t_per, c_per = perf[op]
        total_t += t_per  * cnt * args.iters
        total_c += c_per  * cnt * args.iters

    # 4) Print results
    model = BENCH_DIR.name  # directory name as protocol label
    print(f"\n=== {model} (sim) | layers {args.layer} | iters {args.iters} ===")
    print(f"Ops   : {ops}")
    print(f"Time  : {total_t*1e3:.2f} ms (sim)")
    print(f"Comm  : {total_c/1024:.2f} KiB total\n")

    # Also print old format for compare_protocols.py
    print(f"Total time        : {total_t:.6f} s")
    print(f"Total communication: {int(total_c)} bytes")

    # 5) Optional CSV
    if args.csv:
        hdr = ["model","layers","iters","time_s","comm_B"]
        row = [model,"-".join(map(str,args.layer)),args.iters,f"{total_t:.6f}",int(total_c)]
        path = pathlib.Path(args.csv)
        write_hdr = not path.exists()
        with open(path,"a",newline="") as fp:
            w = csv.writer(fp)
            if write_hdr: w.writerow(hdr)
            w.writerow(row)
