# PCSP: Patient-Centric Secret-Sharing Protocol (Artifact)

This folder provides a minimal, runnable artifact to accompany the paper:
“PCSP: Patient-Centric Secret-Sharing Protocol for Privacy Biomedical Inference”.

It includes a compact implementation of the ABI and a simulator that executes
in plaintext while accounting for the online round and byte costs defined in
the paper. A minimal dataset and a quickstart evaluation script are provided.

## Contents

- `pcsp/config.py` – Global config: fixed-point, link profile, platform constants.
- `pcsp/primitives.py` – Share types, PRF stub, and communication tracker (rounds/bytes).
- `pcsp/abi.py` – ABI operators: `lin`, `trunc_exact`, `relu`, `sigmoid`, `div`.
- `pcsp/compile.py` – Lowers MLP to a sequence of ABI ops (layers + activations).
- `pcsp/preprocess.py` – Placeholders for offline seeds/triples/masks provisioning.
- `pcsp/runtime.py` – Offline/online execution pipeline with accounting.
- `pcsp/datasets.py` – Minimal dataset loader (Pima-like 8 features + label).
- `pcsp/models.py` – Deterministic MLP weights generator for reproducibility.
- `pcsp/eval.py` – CLI to run scenarios and print metrics (rounds/bytes/latency/acc).
- `pcsp/invariants.py` – Invariant predictors for rounds/bytes.
- `pcsp/plotting.py` – Plot scaling curves from CSV into PNGs.
- `pcsp/baselines.py` – Optional wrapper to call external baselines and write CSV.
- `pcsp/calibrate.py` – Operator-constant calibration (Appendix C.1).
- `pcsp/invariants_compact.py` – Boundary sweep + pred vs meas (Appendix C.2–C.3).
- `pcsp/wan_grid.py` – LAN↔WAN robustness grid (Appendix C.4).
- `pcsp/ablation.py` – MAC/audit and nonlinearity/truncation ablations (C.5–C.7).
- `pcsp/memory_profile.py` – Offline material size vs batch/width (C.8).
- `pcsp/main_experiments.py` – Stagewise summary and optional baselines sweep.
- `pcsp/bio_pbmc3k.py` – Bio mini-task (PBMC3k) portability check (optional scanpy).
- `pcsp/data/pima_min.csv` – Minimal 10-row CSV for quick tests.

## Requirements

- Python 3.8+
- `numpy` (for matrix ops) and `matplotlib` (for plotting)
- Install via: `pip install -r requirements.txt`

No external MPC frameworks are required to run the simulator.

## Quickstart (Three Commands)

From the `experiments` directory:

```bash
# 1) Minimal run on tiny dataset
python -m pcsp.eval --scenario quickstart

# 2) Stagewise (checks round invariants across phases)
python -m pcsp.eval --scenario stagewise

# 3) Scaling + plot (writes CSV and PNGs under pcsp/out/)
python -m pcsp.eval --scenario scaling --batches 64,128,256,512,1000 --widths 16,32,64
python -m pcsp.plotting
```

Expected output (example for quickstart):
- Rounds/Bytes plus predicted values from the invariant model
- WAN latency estimate using `link_profile` (RTT, bw)
- Accuracy on the minimal dataset

## Stagewise and Scaling

- Stagewise: `python -m pcsp.eval --scenario stagewise`
- Scaling (writes CSV to `pcsp/out/scaling.csv`):
  - `python -m pcsp.eval --scenario scaling --batches 64,128,256,512,1000 --widths 16,32,64`
- Plot scaling curves (writes PNGs in `pcsp/out/`):
  - `python -m pcsp.plotting`

CSV columns: `stage,width,batch,rounds,bytes,latency_ms,rounds_pred,bytes_pred`

Latency model: `latency_ms = rounds*RTT_ms + (bytes*8)/(bw_gbps*1e9)*1000`.

## Baselines (optional, not part of main flow)

File: `pcsp/baselines.py`

- Purpose: provide a thin wrapper to call your existing `protocols/*/run_inference.py`
  scripts (ABY3, SecureNN, MPSPDZ, Falcon, Swift, Cheetah), parse their console outputs, and write a unified CSV.
- The wrapper auto-detects whether `protocols/` lives at repo root or under `pcsp/protocols/`.
- Run example (writes `pcsp/out/baselines.csv`): `python -m pcsp.baselines`
- Adjust script paths or CLI arguments inside `pcsp/baselines.py` if your scripts differ.

Notes:
- We do not vendor third-party protocol code into `pcsp/`. Keep canonical code under
  `protocols/` (or `pcsp/protocols/`) and call them from the wrapper for clean separation
  and licensing clarity. The paper artifact requires a minimal runnable implementation
  (provided here) and a small dataset; baselines are optional but recommended.

## Notes

- This artifact simulates the online costs and performs plaintext math for
  correctness/metrics. It is designed to validate invariants, scaling trends,
  and end-to-end behavior on a tiny example.
- Exact constants (`alpha`, `rho`, `sigma`, `Rdiv`, and byte coefficients) are
  configurable in `config.py` under `PlatformConsts`.
- The dataset is a synthetic, schema-compatible sample (8 features + label) for
  sanity checks. Replace with your preprocessed UCI Pima/MIMIC-III when needed.

## Appendix scripts (one-liners)

- C.1 Calibration: `python -m pcsp.calibrate` → `pcsp/out/constants.csv`
  - Measurement protocol: 5 runs, same (d,ℓ), same LUT/clip Ω and Newton steps T.
    Linear uses one batched opening per layer; Div uses fixed T Newton steps.
- C.2–C.3 Invariants: `python -m pcsp.invariants_compact` → CSV+PNG
- C.4 WAN grid: `python -m pcsp.wan_grid` → CSV+PNGs (WAN/LAN ratio heatmaps)
- C.5–C.7 Ablations: `python -m pcsp.ablation` → `pcsp/out/ablations.csv`
- C.8 Memory/offline: `python -m pcsp.memory_profile` → `pcsp/out/memory_profile.csv`
- Bio mini-task (optional): `python -m pcsp.bio_pbmc3k` → `pcsp/out/pbmc3k_results.csv`
- Main experiments (subset): `python -m pcsp.main_experiments`

PBMC3k notes: requires `scanpy` and network to download the dataset. If unavailable,
the script prints guidance and exits gracefully.
