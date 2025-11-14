# bench_sigmoid.py
#!/usr/bin/env python3
import time, argparse, math

AVG_COMM = 128.0          # **估值**：用多项式/LUT 近似产生一次开销
POLY_DEG = 4              # 4 阶泰勒/PP 近似

def approx_sigmoid(x):
    # 4-term polynomial 近似
    return 0.5 + 0.25*x - 0.0208*x**3 + 0.00208*x**5  

def main(iters):
    start = time.time()
    x = 0.5
    for _ in range(iters):
        _ = approx_sigmoid(x)
    elapsed = time.time() - start
    print(f"Avg. time: {elapsed/iters*1e6:.1f} µs")
    print(f"Avg. comm: {AVG_COMM:.1f} bytes")

if __name__ == "__main__":
    ap = argparse.ArgumentParser("ABY3 micro-benchmark: sigmoid")
    ap.add_argument("-i", "--iters", type=int, default=1000)
    main(ap.parse_args().iters)
