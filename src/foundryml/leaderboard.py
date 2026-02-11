from copy import deepcopy

from .data import load_csv
from .train import split_xy, train_pipeline
from .evaluate import evaluate
from .save import save_artifacts


def _score(metrics: dict, primary_metric: str, task_type: str) -> float:
    if primary_metric not in metrics:
        raise ValueError(f"primary_metric '{primary_metric}' not found in metrics: {metrics}")

    val = float(metrics[primary_metric])

    if task_type == "regression":
        return val  # lower is better
    return -val     # higher is better => negative for min selection


def run_leaderboard(cfg, model_names: list[str]) -> dict:
    df = load_csv(cfg)
    X_train, X_test, y_train, y_test = split_xy(df, cfg)

    rows = []
    best = None
    best_score = None

    for name in model_names:
        cfg_i = deepcopy(cfg)
        cfg_i.model_name = name

        pipe, feature_info = train_pipeline(X_train, y_train, cfg_i)
        metrics = evaluate(pipe, X_test, y_test, cfg_i)

        row = {"model_name": name, **metrics}
        rows.append(row)

        s = _score(metrics, cfg.primary_metric, cfg.task_type)

        if best is None or s < best_score:
            best = {"model_name": name, "metrics": metrics, "pipe": pipe, "feature_info": feature_info}
            best_score = s

    run_id = save_artifacts(
        best["pipe"],
        cfg,
        best["metrics"],
        best["feature_info"],
        leaderboard_rows=rows,
        best_model=best["model_name"],
    )

    return {
        "best_model": best["model_name"],
        "best_metrics": best["metrics"],
        "primary_metric": cfg.primary_metric,
        "all_results": rows,
        "run_id": run_id,
    }
