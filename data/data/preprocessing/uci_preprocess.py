#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Column names corresponding to CSV indices 0–8
COLUMN_NAMES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
]

def load_and_preprocess(input_csv: str,
                        test_size: float = 0.2,
                        random_state: int = 42):
    """
    Load the Pima Indians Diabetes CSV (no header), filter invalid labels,
    impute missing zeros, standardize features, and split into train/test sets.
    """
    # 1. Load CSV without header, assign names
    df = pd.read_csv(input_csv, header=None, names=COLUMN_NAMES)
    print("[DEBUG] Columns used:", df.columns.tolist())

    # 2. Filter out any rows where Outcome is not 0 or 1
    orig_len = len(df)
    df = df[df['Outcome'].isin([0, 1])]
    filtered_len = len(df)
    print(f"[DEBUG] Filtered invalid labels: {orig_len} → {filtered_len} rows remain")

    # 3. Treat zeros as missing for selected features
    missing_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[missing_cols] = df[missing_cols].replace(0, np.nan)

    # 4. Median imputation
    imputer = SimpleImputer(strategy='median')
    df[missing_cols] = imputer.fit_transform(df[missing_cols])

    # 5. Split features/labels
    X = df.drop('Outcome', axis=1).values
    y = df['Outcome'].values

    # 6. Standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # 7. Decide stratification
    unique, counts = np.unique(y, return_counts=True)
    count_map = dict(zip(unique, counts))
    if counts.min() >= 2:
        strat = y
        print(f"[DEBUG] Stratifying split (class counts: {count_map})")
    else:
        strat = None
        print(f"[DEBUG] Not stratifying (class counts: {count_map})")

    # 8. Train/test split
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=strat
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess UCI Pima Diabetes dataset (headerless CSV)"
    )
    parser.add_argument("--input_csv", "-i", required=True,
                        help="Path to original CSV file")
    parser.add_argument("--test_size", type=float, default=0.2,
                        help="Proportion of test set")
    parser.add_argument("--random_state", type=int, default=42,
                        help="Seed for splitting")
    args = parser.parse_args()

    print("[DEBUG] Loading and preprocessing:", args.input_csv)
    X_train, X_test, y_train, y_test = load_and_preprocess(
        args.input_csv, args.test_size, args.random_state
    )

    # Determine output path
    abs_csv = os.path.abspath(args.input_csv)
    out_dir = os.path.normpath(os.path.join(os.path.dirname(abs_csv), os.pardir, "processed"))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "uci_pima.npz")

    # Save processed arrays
    np.savez(
        out_path,
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test
    )
    print(f"[+] Processed data saved to {out_path}")
