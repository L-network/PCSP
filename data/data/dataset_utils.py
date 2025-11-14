#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
from data.preprocessing.uci_preprocess import load_and_preprocess

# Default location of the raw CSV (adjust as needed)
DEFAULT_UCI_CSV = os.path.join(
    os.path.dirname(__file__),
    "preprocessing",
    "pima-indians-diabetes.csv"
)

def load_uci_pima(test_size: float = None,
                  random_state: int = None):
    """
    Load or preprocess the UCI Pima Indians Diabetes dataset.
    If a pre-saved .npz exists in ../processed, loads that;
    otherwise, runs full preprocessing.

    Returns:
      (X_train, y_train), (X_test, y_test)
    """
    proc_dir = os.path.join(os.path.dirname(__file__), "processed")
    proc_file = os.path.join(proc_dir, "uci_pima.npz")

    if os.path.exists(proc_file):
        data = np.load(proc_file)
        return (data["X_train"], data["y_train"]), \
               (data["X_test"],  data["y_test"])
    else:
        # fallback to on-the-fly preprocessing
        ts = test_size if test_size is not None else 0.2
        rs = random_state if random_state is not None else 42
        return load_and_preprocess(DEFAULT_UCI_CSV, ts, rs)
