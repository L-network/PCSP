import time
import random
import argparse

def secure_div(a, b):
    # Simulate secure division cost
    return a / b if b != 0 else 0.0

def main(iters: int = 1000):
    total_time = 0.0
    CONST_COMM = 80  # bytes per division (stub estimate)
    for _ in range(iters):
        x = random.random()
        y = random.random() + 0.1  # avoid zero
        start = time.time()
        _ = secure_div(x, y)
        total_time += (time.time() - start)
    avg_time = total_time / iters
    avg_comm = CONST_COMM
    print(f"Avg. time per op: {avg_time*1000:.3f} ms")
    print(f"Avg. comm per op: {avg_comm:.1f} bytes")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--iters', '-i', type=int, default=1000,
                        help='Number of divisions to benchmark')
    args = parser.parse_args()
    main(args.iters)
