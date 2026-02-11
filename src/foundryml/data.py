import pandas as pd
from .config import ExperimentConfig

def load_csv(cfg: ExperimentConfig) -> pd.DataFrame:
    df = pd.read_csv(cfg.dataset_path, low_memory=False)

    if cfg.target_col not in df.columns:
        raise ValueError(
            f"Target column '{cfg.target_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Optional sampling for faster iterations
    if cfg.sample_rows:
        if cfg.sample_rows <= 0:
            raise ValueError("sample_rows must be a positive integer.")
        df = df.sample(n=min(cfg.sample_rows, len(df)), random_state=cfg.random_state)

    return df
