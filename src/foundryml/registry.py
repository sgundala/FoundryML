import os
import sqlite3
from dataclasses import asdict
from datetime import datetime
from typing import Optional


DEFAULT_REGISTRY_DIR = os.path.join("reports", "registry")
DEFAULT_DB_PATH = os.path.join(DEFAULT_REGISTRY_DIR, "foundryml_registry.sqlite")


def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def get_db_path(db_path: Optional[str] = None) -> str:
    return db_path or DEFAULT_DB_PATH


def connect(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = get_db_path(db_path)
    _ensure_dir(path)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    return con


def init_db(db_path: Optional[str] = None):
    con = connect(db_path)
    cur = con.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
          run_id TEXT PRIMARY KEY,
          created_at TEXT NOT NULL,
          task_type TEXT NOT NULL,
          model_name TEXT NOT NULL,
          primary_metric TEXT,
          metrics_json TEXT NOT NULL,
          config_json TEXT NOT NULL,
          artifacts_json TEXT NOT NULL
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS stages (
          stage TEXT PRIMARY KEY,
          run_id TEXT NOT NULL,
          promoted_at TEXT NOT NULL,
          note TEXT,
          FOREIGN KEY(run_id) REFERENCES runs(run_id)
        );
        """
    )

    con.commit()
    con.close()


def register_run(
    run_id: str,
    cfg,
    metrics: dict,
    artifacts: dict,
    db_path: Optional[str] = None,
):
    init_db(db_path)
    con = connect(db_path)
    cur = con.cursor()

    created_at = datetime.now().isoformat(timespec="seconds")
    cfg_dict = asdict(cfg) if hasattr(cfg, "__dataclass_fields__") else dict(cfg)

    cur.execute(
        """
        INSERT OR REPLACE INTO runs
        (run_id, created_at, task_type, model_name, primary_metric, metrics_json, config_json, artifacts_json)
        VALUES (?, ?, ?, ?, ?, json(?), json(?), json(?));
        """,
        (
            run_id,
            created_at,
            cfg_dict.get("task_type", ""),
            cfg_dict.get("model_name", ""),
            cfg_dict.get("primary_metric", None),
            _to_json(metrics),
            _to_json(cfg_dict),
            _to_json(artifacts),
        ),
    )

    con.commit()
    con.close()


def list_runs(limit: int = 50, db_path: Optional[str] = None) -> list[dict]:
    init_db(db_path)
    con = connect(db_path)
    cur = con.cursor()

    cur.execute(
        """
        SELECT run_id, created_at, task_type, model_name, primary_metric,
               json_extract(metrics_json, '$') AS metrics_json
        FROM runs
        ORDER BY created_at DESC
        LIMIT ?;
        """,
        (limit,),
    )

    rows = []
    for r in cur.fetchall():
        rows.append(
            {
                "run_id": r["run_id"],
                "created_at": r["created_at"],
                "task_type": r["task_type"],
                "model_name": r["model_name"],
                "primary_metric": r["primary_metric"],
                "metrics": r["metrics_json"],
            }
        )
    con.close()
    return rows


def promote_stage(stage: str, run_id: str, note: str | None = None, db_path: Optional[str] = None):
    init_db(db_path)
    con = connect(db_path)
    cur = con.cursor()

    promoted_at = datetime.now().isoformat(timespec="seconds")
    cur.execute(
        """
        INSERT OR REPLACE INTO stages (stage, run_id, promoted_at, note)
        VALUES (?, ?, ?, ?);
        """,
        (stage, run_id, promoted_at, note),
    )
    con.commit()
    con.close()


def get_stage(stage: str, db_path: Optional[str] = None) -> Optional[dict]:
    init_db(db_path)
    con = connect(db_path)
    cur = con.cursor()

    cur.execute(
        """
        SELECT stage, run_id, promoted_at, note
        FROM stages
        WHERE stage = ?;
        """,
        (stage,),
    )
    r = cur.fetchone()
    con.close()
    if not r:
        return None
    return {"stage": r["stage"], "run_id": r["run_id"], "promoted_at": r["promoted_at"], "note": r["note"]}


def get_run(run_id: str, db_path: Optional[str] = None) -> Optional[dict]:
    init_db(db_path)
    con = connect(db_path)
    cur = con.cursor()
    cur.execute(
        """
        SELECT run_id, created_at, task_type, model_name, primary_metric,
               json_extract(metrics_json,'$') AS metrics,
               json_extract(config_json,'$') AS config,
               json_extract(artifacts_json,'$') AS artifacts
        FROM runs
        WHERE run_id = ?;
        """,
        (run_id,),
    )
    r = cur.fetchone()
    con.close()
    if not r:
        return None
    return {
        "run_id": r["run_id"],
        "created_at": r["created_at"],
        "task_type": r["task_type"],
        "model_name": r["model_name"],
        "primary_metric": r["primary_metric"],
        "metrics": r["metrics"],
        "config": r["config"],
        "artifacts": r["artifacts"],
    }


def _to_json(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False)
