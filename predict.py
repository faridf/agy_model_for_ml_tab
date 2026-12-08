#!/usr/bin/env python3
"""
qei-repro/1 prediction script for HydridePhysics-Antigravity.

Reads QEI_TEST_CSV (no labels) and QEI_MODEL_DIR/model.joblib, writes
QEI_PRED_CSV with exact header `row_id,pred` and finite predictions in
the round's target unit.
"""
import os
import pathlib
import joblib
import numpy as np
import pandas as pd

from features import build_physics_features


def main() -> None:
    test_csv = pathlib.Path(os.environ["QEI_TEST_CSV"])
    model_dir = pathlib.Path(os.environ["QEI_MODEL_DIR"])
    pred_csv = pathlib.Path(os.environ["QEI_PRED_CSV"])

    artifact = joblib.load(model_dir / "model.joblib")
    unit = artifact["unit"]
    feature_names = artifact["feature_names"]
    models = artifact["models"]
    weights = artifact["weights"]

    df = pd.read_csv(test_csv)
    X_df = build_physics_features(df).reindex(columns=feature_names)
    X = X_df.values.astype(np.float64)

    pred = np.zeros(len(df), dtype=np.float64)
    if unit == "K":
        for name, w in weights.items():
            raw = models[name].predict(X)
            if name.endswith("_sq"):
                p_k = np.clip(raw, 0.0, 100.0) ** 2
            elif name.endswith("_lg"):
                p_k = 10.0 ** np.clip(raw, -2.0, 2.75)
            else:
                p_k = np.clip(raw, 0.0, 10000.0)
            pred += w * p_k
        pred = np.clip(pred, 0.0, 10000.0)
    elif unit == "log10_K":
        for name, w in weights.items():
            raw = models[name].predict(X)
            if name.endswith("_sq"):
                p_l = np.log10(np.clip(np.clip(raw, 0.0, 100.0) ** 2, 0.1, 10000.0))
            elif name.endswith("_p25"):
                p_l = np.log10(np.clip(np.clip(raw, 0.0, 10.0) ** 4, 0.1, 10000.0))
            else:
                p_l = np.clip(raw, -3.0, 3.0)
            pred += w * p_l
        pred = np.clip(pred, -3.0, 3.0)
    else:
        raise ValueError(f"Unsupported unit: {unit}")

    if not np.all(np.isfinite(pred)):
        raise RuntimeError("Non-finite predictions generated")

    out = pd.DataFrame({"row_id": df["row_id"].values, "pred": pred})
    pred_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(pred_csv, index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
