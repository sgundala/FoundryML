import json
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .registry import get_stage, get_run
from .predict import predict_one
from .schema import load_run_schema


class PredictRequest(BaseModel):
    row: dict


def create_app(stage: str = "prod") -> FastAPI:
    app = FastAPI(title="FoundryML", version="0.1.0")

    stage_info = get_stage(stage)
    if not stage_info:
        # App can still boot, but endpoints will error until promotion happens
        active_run_id = None
    else:
        active_run_id = stage_info["run_id"]

    def _require_active_run():
        nonlocal active_run_id
        stage_info2 = get_stage(stage)
        if not stage_info2:
            raise HTTPException(status_code=404, detail=f"No run promoted to stage '{stage}'.")
        active_run_id = stage_info2["run_id"]
        run = get_run(active_run_id)
        if not run:
            raise HTTPException(status_code=404, detail=f"Run not found in registry: {active_run_id}")
        return run

    @app.get("/health")
    def health():
        return {"ok": True, "stage": stage, "active_run_id": active_run_id}

    @app.get("/model-info")
    def model_info():
        run = _require_active_run()
        return {
            "stage": stage,
            "run_id": run["run_id"],
            "created_at": run["created_at"],
            "task_type": run["task_type"],
            "model_name": run["model_name"],
            "primary_metric": run["primary_metric"],
            "metrics": run["metrics"],
        }

    @app.get("/schema")
    def schema():
        run = _require_active_run()
        rid = run["run_id"]
        return load_run_schema(rid)

    @app.post("/predict")
    def predict(req: PredictRequest):
        run = _require_active_run()
        rid = run["run_id"]
        artifacts = run["artifacts"]
        model_path = artifacts.get("model_path")
        config_path = artifacts.get("config_path")
        feature_cols_path = artifacts.get("feature_columns_path")

        if not (model_path and os.path.exists(model_path)):
            raise HTTPException(status_code=500, detail="Model artifact missing on disk.")
        if not (config_path and os.path.exists(config_path)):
            raise HTTPException(status_code=500, detail="Config artifact missing on disk.")
        if not (feature_cols_path and os.path.exists(feature_cols_path)):
            raise HTTPException(status_code=500, detail="Feature columns artifact missing on disk.")

        with open(config_path, "r") as f:
            cfg = json.load(f)
        target_transform = cfg.get("target_transform", "none")

        with open(feature_cols_path, "r") as f:
            expected_cols = json.load(f)["feature_columns"]

        df = predict_one(
            model_path=model_path,
            row_json=json.dumps(req.row),
            expected_cols=expected_cols,
            target_transform=target_transform,
        )
        # Return simple JSON
        return {
            "run_id": rid,
            "prediction_raw": float(df.loc[0, "prediction_raw"]),
            "prediction": float(df.loc[0, "prediction"]),
        }

    return app
