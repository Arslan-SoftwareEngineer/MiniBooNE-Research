"""Build the event catalogue served by the PHP API (backend-php/data/events.json).

Two sources:

  python dataset/make_catalog.py
      Uses the 6 real held-out events stored in frontend/public/model_info.json
      (works without the 59 MB dataset; this is what ships in the repo).

  python dataset/make_catalog.py --csv dataset/MiniBooNE_PID.csv --n 60
      Draws N events (half signal, half background) from the SAME held-out 20 % test split that
      ml-service/train.py uses (stratified, random_state=42), so catalogue events were never seen
      in training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "backend-php" / "data" / "events.json"


def describe(label: str, n: int) -> str:
    kind = "electron-neutrino candidate" if label == "signal" else "muon-neutrino background event"
    return f"Held-out MiniBooNE {kind} (#{n})."


def from_model_info(path: Path) -> list[dict]:
    info = json.loads(path.read_text(encoding="utf-8"))
    names = [f["name"] for f in sorted(info["features"], key=lambda f: int(f["name"].split("_")[-1]))]
    events, counters = [], {"signal": 0, "background": 0}
    for s in info["samples"]:
        label = "signal" if s["y"] == 1 else "background"
        counters[label] += 1
        events.append({
            "id": f"evt-{len(events) + 1:03d}",
            "label": label,
            "description": describe(label, counters[label]),
            "features": dict(zip(names, s["values"])),
        })
    return events


def from_csv(csv: Path, n: int) -> list[dict]:
    import numpy as np
    from sklearn.model_selection import train_test_split

    sys.path.insert(0, str(ROOT / "ml-service"))
    import train  # noqa: E402

    X_df, y = train.load_file(csv)
    X_df, y, _ = train.drop_missing_code(X_df, y)
    features = list(X_df.columns)
    _, X_test, _, y_test = train_test_split(X_df.to_numpy(float), y, test_size=0.2,
                                            random_state=42, stratify=y)
    half = max(1, n // 2)
    events, counters = [], {"signal": 0, "background": 0}
    picks = [(1, "signal"), (0, "background")]
    pools = {lab: np.flatnonzero(y_test == v)[:half] for v, lab in picks}
    for i in range(half):
        for v, lab in picks:
            if i < len(pools[lab]):
                counters[lab] += 1
                events.append({
                    "id": f"evt-{len(events) + 1:03d}",
                    "label": lab,
                    "description": describe(lab, counters[lab]),
                    "features": {f: float(x) for f, x in zip(features, X_test[pools[lab][i]])},
                })
    return events


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--model-info", type=Path, default=ROOT / "frontend" / "public" / "model_info.json")
    args = ap.parse_args()

    events = from_csv(args.csv, args.n) if args.csv else from_model_info(args.model_info)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(events, indent=1), encoding="utf-8")
    print(f"wrote {len(events)} events to {OUT}")


if __name__ == "__main__":
    main()
