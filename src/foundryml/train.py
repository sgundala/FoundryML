from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import ExperimentConfig
from .preprocessing import infer_feature_types, build_preprocessor
from .models import get_model
from .cleaning import clean_numeric_target, apply_target_transform


def split_xy(df, cfg: ExperimentConfig):
    y = clean_numeric_target(df[cfg.target_col])
    X = df.drop(columns=[cfg.target_col])

    # Drop very high-cardinality columns to prevent OneHot explosion
    high_card_cols = [c for c in X.columns if X[c].nunique(dropna=True) > cfg.max_cardinality]
    if high_card_cols:
        X = X.drop(columns=high_card_cols)

    # drop rows where target could not be parsed
    mask = y.notna()
    X = X.loc[mask]
    y = y.loc[mask]

    # Apply target transform for regression (train-time)
    if cfg.task_type == "regression":
        y = apply_target_transform(y, cfg.target_transform)

    return train_test_split(
        X, y,
        test_size=cfg.test_size,
        random_state=cfg.random_state
    )


def train_pipeline(X_train, y_train, cfg: ExperimentConfig):
    feature_info = infer_feature_types(X_train)
    pre = build_preprocessor(feature_info)
    model = get_model(cfg)

    pipe = Pipeline([
        ("preprocess", pre),
        ("model", model),
    ])

    pipe.fit(X_train, y_train)
    return pipe, feature_info
