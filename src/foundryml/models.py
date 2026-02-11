from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from .config import ExperimentConfig

def get_model(cfg: ExperimentConfig):
    if cfg.task_type == "regression":
        if cfg.model_name == "linear":
            return LinearRegression()
        return RandomForestRegressor(
            n_estimators=400,
            random_state=cfg.random_state,
            n_jobs=-1,
        )

    # classification
    if cfg.model_name == "logistic":
        return LogisticRegression(max_iter=2000)
    return RandomForestClassifier(
        n_estimators=400,
        random_state=cfg.random_state,
        n_jobs=-1,
    )
