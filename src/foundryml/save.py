import json, os
from datetime import datetime
import joblib

from .config import ExperimentConfig
from .report import write_run_report
from .registry import register_run


def _run_id(cfg: ExperimentConfig) -> str:
    return cfg.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")


def save_artifacts(
    pipe,
    cfg: ExperimentConfig,
    metrics: dict,
    feature_info,
    leaderboard_rows: list[dict] | None = None,
    best_model: str | None = None,
):
    run_id = _run_id(cfg)

    model_dir = os.path.join("models", run_id)
    report_dir = os.path.join("reports", run_id)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    # Save model
    model_path = os.path.join(model_dir, "model.joblib")
    joblib.dump(pipe, model_path)

    # Save JSON artifacts
    metrics_path = os.path.join(report_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    feat_dict = {"numeric": feature_info.numeric, "categorical": feature_info.categorical}
    feature_info_path = os.path.join(report_dir, "feature_info.json")
    with open(feature_info_path, "w") as f:
        json.dump(feat_dict, f, indent=2)

    # Full expected raw input columns
    feature_columns = feature_info.numeric + feature_info.categorical
    feature_cols_path = os.path.join(report_dir, "feature_columns.json")
    with open(feature_cols_path, "w") as f:
        json.dump({"feature_columns": feature_columns}, f, indent=2)

    cfg_dict = cfg.__dict__
    config_path = os.path.join(report_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(cfg_dict, f, indent=2)

    # Markdown report
    report_md_path = write_run_report(
        report_dir=report_dir,
        run_id=run_id,
        cfg_dict=cfg_dict,
        metrics=metrics,
        feature_info=feat_dict,
        leaderboard_rows=leaderboard_rows,
        best_model=best_model,
    )

    # Registry: record artifacts for serving/promoting
    artifacts = {
        "model_path": model_path,
        "metrics_path": metrics_path,
        "config_path": config_path,
        "feature_info_path": feature_info_path,
        "feature_columns_path": feature_cols_path,
        "report_md_path": report_md_path,
    }
    if best_model is not None:
        artifacts["best_model"] = best_model
    if leaderboard_rows is not None:
        artifacts["leaderboard_rows"] = leaderboard_rows

    register_run(run_id=run_id, cfg=cfg, metrics=metrics, artifacts=artifacts)

    return run_id
