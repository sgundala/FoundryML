import json
import os
import numpy as np
import pandas as pd
import joblib

from .cleaning import invert_target_transform


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    return joblib.load(model_path)


def _ensure_columns(X: pd.DataFrame, expected_cols: list[str]) -> pd.DataFrame:
    """
    Add any missing expected columns as np.nan and reorder columns.
    Extra columns are allowed (they will be ignored by ColumnTransformer if not referenced).
    """
    for c in expected_cols:
        if c not in X.columns:
            X[c] = np.nan  # IMPORTANT: use np.nan (not pd.NA) for sklearn compatibility

    # Keep expected columns first in a stable order (extras appended)
    ordered = expected_cols + [c for c in X.columns if c not in expected_cols]
    X = X[ordered]

    # Normalize pandas missing values for sklearn
    X = X.replace({pd.NA: np.nan})
    return X


def predict_one(
    model_path: str,
    row_json: str,
    expected_cols: list[str] | None = None,
    target_transform: str = "none",
) -> pd.DataFrame:
    model = load_model(model_path)
    row = json.loads(row_json)
    X = pd.DataFrame([row])

    if expected_cols:
        X = _ensure_columns(X, expected_cols)

    pred_raw = model.predict(X)
    pred = invert_target_transform(pred_raw, target_transform)

    out = pd.DataFrame({
        "prediction_raw": pred_raw,
        "prediction": pred,
    })
    return out


def predict_csv(
    model_path: str,
    csv_path: str,
    expected_cols: list[str] | None = None,
    target_transform: str = "none",
) -> pd.DataFrame:
    model = load_model(model_path)
    X = pd.read_csv(csv_path, low_memory=False)

    if expected_cols:
        X = _ensure_columns(X, expected_cols)

    pred_raw = model.predict(X)
    pred = invert_target_transform(pred_raw, target_transform)

    out = X.copy()
    out["prediction_raw"] = pred_raw
    out["prediction"] = pred
    return out
