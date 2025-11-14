from __future__ import annotations

"""
Bio mini-task (PBMC3k) for portability validation.

Pipeline:
- Load 10x PBMC3k via scanpy (sc.datasets.pbmc3k())
- Preprocess: normalize_total -> log1p -> highly_variable_genes -> scale -> PCA(n=8)
- Label: B vs T using simple marker-based rule (MS4A1/CD79A vs CD3D/CD3E)
- Train a tiny MLP (8->16->1) in plaintext with numpy (few epochs)
- Evaluate via PCSP runtime (rounds/bytes/latency/accuracy) and save CSV

Notes:
- scanpy and anndata are optional; if unavailable or no network, prints guidance.
"""

import os
import csv
import numpy as np

from .config import Config
from .runtime import run_inference


def try_load_pbmc3k():
    try:
        import scanpy as sc
    except Exception as e:
        print("scanpy not available. Install via `pip install scanpy` and ensure network access.")
        return None
    try:
        adata = sc.datasets.pbmc3k()
        return adata
    except Exception as e:
        print("Failed to load PBMC3k (network needed). Error:", e)
        return None


def preprocess_pca8(adata):
    import scanpy as sc
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, flavor='seurat', n_top_genes=1000)
    adata = adata[:, adata.var['highly_variable']].copy()
    sc.pp.scale(adata, max_value=10.0)
    sc.tl.pca(adata, n_comps=8, svd_solver='arpack')
    X = adata.obsm['X_pca']  # (cells, 8)
    # marker-based labeling: B vs T
    def get(gene):
        if gene in adata.var_names:
            return adata[:, gene].X.A.flatten() if hasattr(adata[:, gene].X, 'A') else np.array(adata[:, gene].X).flatten()
        return np.zeros(adata.n_obs)
    b_score = get('MS4A1') + get('CD79A')
    t_score = get('CD3D') + get('CD3E')
    keep = (b_score > 0) | (t_score > 0)
    X = X[keep]
    y = (b_score[keep] > t_score[keep]).astype(np.float64)
    return X, y


def train_mlp_numpy(X, y, hidden=16, epochs=50, lr=0.1, seed=0):
    rs = np.random.RandomState(seed)
    n, d = X.shape
    W1 = rs.randn(hidden, d) * 0.1
    b1 = np.zeros(hidden)
    W2 = rs.randn(1, hidden) * 0.1
    b2 = np.zeros(1)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    for _ in range(epochs):
        # forward
        Hpre = X @ W1.T + b1  # (n,h)
        H = np.maximum(Hpre, 0)
        Opre = H @ W2.T + b2  # (n,1)
        Y = sigmoid(Opre).reshape(-1)
        # gradients (binary cross entropy)
        dOpre = (Y - y).reshape(-1, 1)  # (n,1)
        dW2 = dOpre.T @ H / n
        db2 = dOpre.mean(axis=0)
        dH = dOpre @ W2
        dH[Hpre <= 0] = 0
        dW1 = dH.T @ X / n
        db1 = dH.mean(axis=0)
        # update
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1
    return (W1, b1), (W2, b2)


def accuracy(y_true, y_prob, thr=0.5):
    y_hat = (y_prob >= thr).astype(np.int32)
    return float((y_hat == y_true.astype(np.int32)).mean())


def main():
    adata = try_load_pbmc3k()
    if adata is None:
        print("PBMC3k mini-task skipped. Please install scanpy and allow dataset download.")
        return
    X, y = preprocess_pca8(adata)
    print(f"PBMC3k: using {X.shape[0]} cells with 8 PCs; positive={int(y.sum())}")

    cfg = Config()
    cfg.net.input_dim = 8
    cfg.net.width = 16
    cfg.batch = X.shape[0]

    (W1, b1), (W2, b2) = train_mlp_numpy(X, y, hidden=cfg.net.width, epochs=80, lr=0.1)

    # Plug weights into PCSP runtime
    from .runtime import np as _np  # just to reference numpy
    params = [(W1, b1), (W2, b2)]
    y_prob, stats = run_inference(cfg, params, X)
    from .eval import _latency_ms
    lat = _latency_ms(stats.rounds, stats.bytes, cfg)
    acc = accuracy(y, y_prob)

    out_dir = os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "pbmc3k_results.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cells", "rounds", "bytes", "latency_ms", "accuracy"])
        w.writeheader(); w.writerow({
            "cells": X.shape[0], "rounds": stats.rounds, "bytes": stats.bytes, "latency_ms": lat, "accuracy": acc
        })
    print(f"PBMC3k mini-task results → {out_csv}")


if __name__ == "__main__":
    main()

