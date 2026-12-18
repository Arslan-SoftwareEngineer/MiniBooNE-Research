"""train.py must write exactly the schema that the Angular app and the paper tooling read.

Regression test: an earlier train.py used model names (baseline/robust) and omitted fields
(collapse_alpha, n_rows, samples ...) that docs/results.json and the frontend rely on.
"""
import json

import joblib
import numpy as np
import pandas as pd

import train


def test_missing_code_rows_removed():
    X = pd.DataFrame(np.ones((5, 3)))
    X.iloc[2, 1] = -999
    y = np.array([0, 1, 0, 1, 1])
    X2, y2, n = train.drop_missing_code(X, y)
    assert n == 1 and len(X2) == 4 and y2.tolist() == [0, 1, 1, 1]


def test_train_main_writes_complete_schema(tmp_path):
    assert train.main(["--source", "synthetic", "--quick", "--artifacts-dir", str(tmp_path)]) == 0

    res = json.loads((tmp_path / "public" / "results.json").read_text())
    info = json.loads((tmp_path / "public" / "model_info.json").read_text())
    bundle = joblib.load(tmp_path / "models" / "model_bundle.joblib")

    for key in ("model_id", "synthetic", "source", "n_rows", "n_features", "n_train", "n_test",
                "split", "replication", "dropout", "noise", "top_features", "bottom_features"):
        assert key in res, key
    assert res["n_train"] + res["n_test"] == res["n_rows"]
    assert res["dropout"]["rates"][0] == 0.0 and res["dropout"]["seeds"] == train.N_SEEDS
    expected = {"xgb_baseline", "xgb_robust", "mlp", "xgb_baseline_mean_impute"}
    assert expected == set(res["dropout"]["series"])
    for group in ("top", "bottom"):
        g = res["noise"]["groups"][group]
        assert set(g["series"]) == {"xgb_baseline", "xgb_robust", "mlp"}
        assert set(g["collapse_alpha"]) == set(g["series"])
        assert len(g["series"]["mlp"]["mean"]) == len(res["noise"]["alphas"])
    assert [m["model"] for m in res["replication"]] == ["xgb_baseline", "xgb_robust", "mlp"]

    assert info["model_id"] == res["model_id"] == bundle["model_id"]
    assert info["n_train"] == res["n_train"]
    assert len(info["samples"]) == 6 and {s["y"] for s in info["samples"]} == {0, 1}
    assert {"baseline", "robust"} <= set(bundle["models"])
    assert (tmp_path / "test_payload.json").exists()
    # scratch mode must not touch the files the repo ships with
    assert not (train.ROOT / "frontend" / "public" / "results.json").read_text().count(res["model_id"])
