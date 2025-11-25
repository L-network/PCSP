#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import time
import argparse


def main(iters: int):
    # 微基准：本地 ReLU 耗时
    x = -1
    start = time.time()
    for _ in range(iters):
        _ = x if x > 0 else 0
    elapsed = time.time() - start

    avg_time = elapsed / iters
    print(f"Avg. time per op: {avg_time*1000:.3f} ms")
    print(f"Avg. comm per op: {AVG_COMM:.1f} bytes")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="SecureNN micro-benchmark: ReLU")
    p.add_argument("--iters", "-i", type=int, default=1000,
                   help="Number of ReLUs to benchmark")
    args = p.parse_args()
    main(args.iters)
