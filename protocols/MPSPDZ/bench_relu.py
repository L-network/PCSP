import time
import random
import argparse

def secure_relu(x):
    # Simulate secure ReLU cost
    return max(0.0, x)

def main(iters: int = 1000):
    total_time = 0.0
    CONST_COMM = 32  # bytes per ReLU (stub estimate)
    for _ in range(iters):
        x = random.uniform(-1, 1)
        start = time.time()
        _ = secure_relu(x)
        total_time += (time.time() - start)
    avg_time = total_time / iters
    avg_comm = CONST_COMM
    print(f"Avg. time per op: {avg_time*1000:.3f} ms")
    print(f"Avg. comm per op: {avg_comm:.1f} bytes")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--iters', '-i', type=int, default=1000,
                        help='Number of ReLUs to benchmark')
    args = parser.parse_args()
    main(args.iters)