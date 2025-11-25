# Baseline Adapter Spec

To integrate external baselines (e.g., ABY3, SecureNN, MP-SPDZ, Falcon, Swift, Cheetah) with the
`pcsp/baselines.py` wrapper, each baseline should expose a script:

- Path: `protocols/<Proto>/run_inference.py` (or `pcsp/protocols/<Proto>/run_inference.py`)
- CLI arguments (recommended):
  - `--stage {linear|linear+relu|linear+relu+sigmoid}`
  - `--width <int>` (e.g., 16/32/64)
  - `--batch <int>` (number of samples)
- Console output contains the following lines (parsed case-insensitively):
  - `Rounds: <int>`
  - `Bytes: <float>`
  - `Latency(ms): <float>` (optional)
  - `Accuracy: <float>` (optional)

The adapter is tolerant to extra output and only looks for the above patterns.
If your script uses different flags/paths, adjust `SCRIPT_PATHS` or call strings in
`pcsp/baselines.py` accordingly.

This design keeps PCSP artifact minimal and avoids vendoring large third-party
code while enabling one-command comparisons.
