import json
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .registry import get_stage, get_run
from .predict import predict_one
from .schema import load_run_schema
from .bootstrap import bootstrap_demo_to_stage


class PredictRequest(BaseModel):
    row: dict


def create_app(stage: str = "prod", demo_autobootstrap: bool = True) -> FastAPI:
    app = FastAPI(title="FoundryML", version="0.1.0")

    # Auto-bootstrap demo model if prod is empty (great for public deployments)
    if demo_autobootstrap:
        try:
            bootstrap_demo_to_stage(stage=stage)
        except Exception as e:
            # App still boots; endpoints will show meaningful errors
            print(f"[FoundryML] Demo bootstrap failed: {e}")

    def _require_active_run():
        stage_info = get_stage(stage)
        if not stage_info:
            raise HTTPException(status_code=404, detail=f"No run promoted to stage '{stage}'.")
        run_id = stage_info["run_id"]
        run = get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail=f"Run not found in registry: {run_id}")
        return run

    @app.get("/health")
    def health():
        s = get_stage(stage)
        return {"ok": True, "stage": stage, "active_run_id": (s["run_id"] if s else None)}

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
        return load_run_schema(run["run_id"])

    @app.post("/predict")
    def predict(req: PredictRequest):
        run = _require_active_run()
        rid = run["run_id"]
        artifacts = run["ar]()
