from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, f1_score
from .config import ExperimentConfig
from .cleaning import invert_target_transform


def evaluate(pipe, X_test, y_test, cfg: ExperimentConfig) -> dict:
    pred = pipe.predict(X_test)

    if cfg.task_type == "regression":
        # If training used a transform, invert predictions + targets before metrics
        pred_inv = invert_target_transform(pred, cfg.target_transform)
        y_inv = invert_target_transform(y_test, cfg.target_transform)

        mse = mean_squared_error(y_inv, pred_inv)
        rmse = mse ** 0.5
        mae = mean_absolute_error(y_inv, pred_inv)
        return {"rmse": float(rmse), "mae": float(mae)}

    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="weighted")
    return {"accuracy": float(acc), "f1_weighted": float(f1)}
