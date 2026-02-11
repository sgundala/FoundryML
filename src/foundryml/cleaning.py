import numpy as np
import pandas as pd

def clean_numeric_target(y: pd.Series) -> pd.Series:
    """
    Converts numeric-looking strings like '$1,234.00' to float.
    Leaves numeric columns unchanged.
    """
    if pd.api.types.is_numeric_dtype(y):
        return y.astype(float)

    s = y.astype(str).str.strip()
    s = s.str.replace(r"[\$,]", "", regex=True)
    s = s.str.extract(r"([-+]?\d*\.?\d+)")[0]
    return pd.to_numeric(s, errors="coerce").astype(float)


def apply_target_transform(y: pd.Series, transform: str) -> pd.Series:
    """
    Transform target for training. Used only for regression.
    """
    if transform == "none":
        return y
    if transform == "log1p":
        # ensure non-negative for log1p
        y2 = y.copy()
        y2 = y2.clip(lower=0)
        return np.log1p(y2)
    raise ValueError(f"Unknown target_transform: {transform}")


def invert_target_transform(y_pred, transform: str):
    """
    Invert predictions back to original target space.
    """
    if transform == "none":
        return y_pred
    if transform == "log1p":
        return np.expm1(y_pred)
    raise ValueError(f"Unknown target_transform: {transform}")
