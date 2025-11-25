#!/usr/bin/env python3
"""
run_inference.py — auto-bench & simulate one-pass inference cost (Falcon)

Usage:
    python run_inference.py --stage linear+relu+sigmoid --width 16 --batch 64

Requirements:
- Provide bench_<op>.py scripts in this directory; no embedded defaults.
- Outputs standardized lines: Rounds (NA), Bytes, Latency(ms).
"""

import argparse, subprocess, sys, pathlib, re, csv
from typing import Dict, Tuple, List

BENCH_DIR = pathlib.Path(__file__).parent
BENCH_ITERS = 2000
OPS = ["add","mul","div","relu","sigm"]


def bench_op(op: str, allow_default: bool=False) -> Tuple[float,float]:
    script = BENCH_DIR / f"bench_{op}.py"
    if not script.exists():
        if allow_default:
            return (0.0, 0.0)
        raise FileNotFoundError(f"Missing bench for {op}: {script}")
    proc = subprocess.run(
        [sys.executable, str(script), "--iters", str(BENCH_ITERS)],
        capture_output=True, text=True, check=True
    )
    out = proc.stdout
    m = re.search(r"Avg(?:\. time.*?:)?\s*([0-9.]+)\s*([µu]?s|ms)", out)
    n = re.search(r"Avg(?:\. comm.*?:)?\s*([0-9.]+)\s*bytes", out)
    if not (m and n):
        if allow_default:
            return (0.0, 0.0)
        raise RuntimeError(f"Cannot parse bench output for {op}: {out}")
    val, unit = float(m.group(1)), m.group(2)
    t = val * 1e-6 if unit in ("µs","us") else val * 1e-3
    c = float(n.group(1))
    return t, c


def count_ops(layers: List[int], batch: int, stage: str):
    cnt = {op:0 for op in OPS}
    inp, hid, out = layers
    cnt["mul"] += batch * (inp*hid + hid*out)
    cnt["add"] += batch * (hid + out)
    if stage in ("linear+relu", "linear+relu+sigmoid"):
        cnt["relu"] += batch * hid
    if stage == "linear+relu+sigmoid":
        cnt["sigm"] += batch * out
        cnt["div"]  += batch * out
    return cnt


if __name__=="__main__":
    p = argparse.ArgumentParser("Auto-bench & simulate inference cost")
    p.add_argument("layer", nargs="*", type=int, help="optional explicit layers e.g. 8 16 1")
    p.add_argument("-i","--iters", type=int, default=1, help="repetitions")
    p.add_argument("--stage", choices=["linear","linear+relu","linear+relu+sigmoid"], default="linear+relu+sigmoid")
    p.add_argument("--width", type=int, default=16, help="hidden width")
    p.add_argument("--batch", type=int, default=64, help="batch size")
    p.add_argument("--input", type=int, default=8, help="input dim")
    p.add_argument("--csv", metavar="FILE", help="append CSV row")
    p.add_argument("--allow-defaults", action="store_true", help="allow zero fallbacks if bench missing")
    args = p.parse_args()

    layers = args.layer if args.layer else [args.input, args.width, 1]

    perf: Dict[str,Tuple[float,float]] = {}
    for op in OPS:
        perf[op] = bench_op(op, allow_default=args.allow_defaults)

    ops = count_ops(layers, args.batch, args.stage)

    total_t = total_c = 0.0
    for op, cnt in ops.items():
        t_per, c_per = perf[op]
        total_t += t_per  * cnt * args.iters
        total_c += c_per  * cnt * args.iters

    model = BENCH_DIR.name  # directory name as protocol label
    print(f"\n=== {model} (sim) | layers {layers} | stage {args.stage} | batch {args.batch} | iters {args.iters} ===")
    print(f"Ops   : {ops}")
    print(f"Time  : {total_t*1e3:.2f} ms (sim)")
    print(f"Comm  : {total_c/1024:.2f} KiB total\n")

    print(f"Rounds: NA")
    print(f"Bytes: {total_c}")
    print(f"Latency(ms): {total_t*1e3:.6f}")

    if args.csv:
        hdr = ["model","layers","stage","batch","iters","time_s","comm_B"]
        row = [model,"-".join(map(str,layers)),args.stage,args.batch,args.iters,f"{total_t:.6f}",int(total_c)]
        path = pathlib.Path(args.csv)
        write_hdr = not path.exists()
        with open(path,"a",newline="") as fp:
            w = csv.writer(fp)
            if write_hdr: w.writerow(hdr)
            w.writerow(row)
