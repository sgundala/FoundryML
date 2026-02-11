from dataclasses import dataclass
from typing import Optional, Literal

TaskType = Literal["regression", "classification"]
TargetTransform = Literal["none", "log1p"]

@dataclass
class ExperimentConfig:
    dataset_path: str
    target_col: str
    task_type: TaskType = "regression"

    test_size: float = 0.2
    random_state: int = 42

    model_name: str = "random_forest"
    run_id: Optional[str] = None

    # platform knobs
    sample_rows: int | None = None
    max_cardinality: int = 300

    # NEW: target transform for regression
    target_transform: TargetTransform = "none"

    # NEW: how leaderboard picks best model
    primary_metric: str = "rmse"   # for regression: "rmse" or "mae"; for classification: "f1_weighted" or "accuracy"
