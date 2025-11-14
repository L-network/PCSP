#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import time
import argparse

# 模拟 ABY3 每次乘法的通信量（字节），可根据真实协议调整
AVG_COMM = 256.0  

def main(iters: int):
    # 微基准：仅测量本地乘法耗时
    start = time.time()
    for _ in range(iters):
        _ = 123 * 456
    elapsed = time.time() - start

    avg_time = elapsed / iters
    print(f"Avg. time per op: {avg_time*1000:.3f} ms")
    print(f"Avg. comm per op: {AVG_COMM:.1f} bytes")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ABY3 micro-benchmark: mul")
    p.add_argument("--iters", "-i", type=int, default=1000,
                   help="Number of multiplies to benchmark")
    args = p.parse_args()
    main(args.iters)
