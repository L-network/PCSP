#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import time
import argparse


def main(iters: int):
    # 微基准：本地浮点除法耗时
    start = time.time()
    for _ in range(iters):
        _ = 123456.0 / 789.0
    elapsed = time.time() - start

    avg_time = elapsed / iters
    print(f"Avg. time per op: {avg_time*1000:.3f} ms")
    print(f"Avg. comm per op: {AVG_COMM:.1f} bytes")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="SecureNN micro-benchmark: div")
    p.add_argument("--iters", "-i", type=int, default=1000,
                   help="Number of divisions to benchmark")
    args = p.parse_args()
    main(args.iters)
