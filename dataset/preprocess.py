"""Dataset summary and (optional) cleaned export. Uses exactly the loaders/cleaning of ml-service/train.py.

    python dataset/preprocess.py                              # summary of dataset/MiniBooNE_PID.csv
    python dataset/preprocess.py --out dataset/MiniBooNE_clean.csv   # also write the cleaned table
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml-service"))
import train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / "dataset" / "MiniBooNE_PID.csv")
    ap.add_argument("--out", type=Path, default=None, help="write the cleaned table (features + signal)")
    args = ap.parse_args()

    X, y = train.load_file(args.csv)
    n_source = len(X)
    X, y, n_missing = train.drop_missing_code(X, y)
    print(f"source events          : {n_source:,}")
    print(f"removed (-999 code)    : {n_missing:,}")
    print(f"events kept            : {len(X):,}")
    print(f"features               : {X.shape[1]}")
    print(f"signal (electron nu)   : {int(y.sum()):,} ({y.mean():.1%})")
    print(f"background (muon nu)   : {int((1 - y).sum()):,} ({1 - y.mean():.1%})")
    print(f"constant features      : {int((X.nunique() <= 1).sum())}")
    print("split used by train.py : 80/20 stratified, random_state=42; z-score scaling inside the MLP pipeline only")

    if args.out:
        out = X.copy()
        out["signal"] = y.astype(bool)
        out.to_csv(args.out, index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
