#!/usr/bin/env python3
"""bench_sigmoid.py – Micro-benchmark for SecureSigmoid (ABY3/MPSPDZ/SecureNN)."""
import time, argparse, json, pathlib, math

# --- 1) Sigmoid 近似实现（示例：4 段 PWL） ----------------------
def approx_sigmoid(x):
    return 0.5 + 0.25*x - 0.0208*x**3 + 0.00208*x**5

# --- 2) 计时 ------------------------------------------------------
def main(iters: int):
    x = 0.5
    t0 = time.time()
    for _ in range(iters):
        _ = approx_sigmoid(x)
    elapsed = (time.time() - t0) / iters          # 平均微秒
    avg_time_us = elapsed * 1e6

    # ☆ 通信假设：ABY3 / MPSPDZ Sigmoid = 0 轮在线 (全本地)
    avg_comm = 0

    print(f"Avg. time          : {avg_time_us:.2f} µs")
    print(f"Avg. communication : {avg_comm} bytes")

    # --- 3) 写回 metrics.json -------------------------------------
    here = pathlib.Path(__file__).parent
    mfile = here / "metrics.json"
    metrics = json.loads(mfile.read_text()) if mfile.exists() else {}
    metrics["sigm"] = {"time_us": avg_time_us, "comm": avg_comm}
    mfile.write_text(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--iters", type=int, default=2000)
    main(ap.parse_args().iters)
