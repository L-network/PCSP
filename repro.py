from __future__ import annotations

"""Appendix C.9: Reproducibility block.
Prints environment info and example commands.
"""

import platform
import sys
import numpy as np


def main():
    print("Reproducibility info")
    print(f"Python: {platform.python_version()}")
    print(f"Platform: {platform.platform()}")
    print(f"NumPy: {np.__version__}")
    print()
    print("Fixed-point regime and LUT/Div steps are configured in pcsp/config.py")
    print("Example commands:")
    print("  python -m pcsp.eval --scenario quickstart")
    print("  python -m pcsp.eval --scenario scaling --batches 64,128,256,512,1000 --widths 16,32,64")
    print("  python -m pcsp.invariants_compact")
    print("  python -m pcsp.calibrate")
    print("  python -m pcsp.wan_grid")
    print("  python -m pcsp.ablation")
    print("  python -m pcsp.memory_profile")


if __name__ == "__main__":
    main()

