import argparse
import json
import os
import yaml

from .config import ExperimentConfig
from .data import load_csv
from .train import split_xy, train_pipeline
from .evaluate import evaluate
from .save import save_artifacts
from .leaderboard import run_leaderboard
from .predict import predict_one, predict_csv
from .schema import print_schema
from .doctor import doctor_report, print_doctor_summary
from .explain import explain_run

from .registry import list_runs, promote_stage, get_stage


def run_from_config(config_path: str):
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)
    cfg = ExperimentConfig(**raw)

    df = load_csv(cfg)
    X_train, X_test, y_train, y_test = split_xy(df, cfg)

    pipe, feature_info = train_pipeline(X_train, y_train, cfg)
    metrics = evaluate(pipe, X_test, y_test, cfg)
    run_id = save_artifacts(pipe, cfg, metrics, feature_info)

    print("\n✅ FoundryML run complete")
    print("Run ID:", run_id)
    print("Metrics:", metrics)
    print(f"Saved: models/{run_id}/model.joblib")
    print(f"Saved: reports/{run_id}/REPORT.md")


def leaderboard_from_config(config_path: str, models_csv: str):
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)
    cfg = ExperimentConfig(**raw)

    model_names = [m.strip() for m in models_csv.split(",") if m.strip()]
    out = run_leaderboard(cfg, model_names)

    print("\n✅ FoundryML leaderboard complete")
    print("Primary metric:", out["primary_metric"])
    print("Best model:", out["best_model"])
    print("Best metrics:", out["best_metrics"])
    print("All results:", out["all_results"])
    print("Run ID:", out["run_id"])
    print(f"Saved: models/{out['run_id']}/model.joblib")
    print(f"Saved: reports/{out['run_id']}/REPORT.md")


def _load_run_metadata(run_id: str):
    model_path = os.path.join("models", run_id, "model.joblib")
    cfg_path = os.path.join("reports", run_id, "config.json")
    feat_path = os.path.join("reports", run_id, "feature_columns.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"Feature columns not found: {feat_path}")

    with open(cfg_path, "r") as f:
        cfg_dict = json.load(f)

    with open(feat_path, "r") as f:
        feature_cols = json.load(f)["feature_columns"]

    target_transform = cfg_dict.get("target_transform", "none")
    return model_path, feature_cols, target_transform


def predict_cmd(run_id: str | None, model_path: str | None, row: str | None, csv_path: str | None, out_path: str | None):
    expected_cols = None
    target_transform = "none"

    if run_id:
        model_path, expected_cols, target_transform = _load_run_metadata(run_id)
    else:
        if not model_path:
            raise ValueError("Provide either --run-id or --model.")

    if row:
        df_out = predict_one(model_path, row, expected_cols=expected_cols, target_transform=target_transform)
        print(df_out.to_string(index=False))
        return

    if csv_path:
        df_out = predict_csv(model_path, csv_path, expected_cols=expected_cols, target_transform=target_transform)
        if out_path:
            df_out.to_csv(out_path, index=False)
            print(f"✅ Wrote predictions to: {out_path}")
        else:
            print(df_out.head(20).to_string(index=False))
        return

    raise ValueError("You must provide either --row JSON or --csv path.")


def doctor_cmd(config_path: str):
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)
    cfg = ExperimentConfig(**raw)
    df = load_csv(cfg)

    rep = doctor_report(df, cfg.target_col, max_cardinality=cfg.max_cardinality)
    print_doctor_summary(rep)


def runs_cmd(limit: int):
    rows = list_runs(limit=limit)
    print("\n📚 FoundryML Runs (latest first)")
    for r in rows:
        print(
            f"- {r['run_id']} | {r['created_at']} | {r['task_type']} | {r['model_name']} | "
            f"primary={r['primary_metric']} | metrics={r['metrics']}"
        )


def promote_cmd(stage: str, run_id: str, note: str | None):
    promote_stage(stage=stage, run_id=run_id, note=note)
    print(f"✅ Promoted run {run_id} to stage '{stage}'")


def stage_cmd(stage: str):
    s = get_stage(stage)
    if not s:
        print(f"Stage '{stage}': (empty)")
        return
    print(f"Stage '{stage}': run_id={s['run_id']} promoted_at={s['promoted_at']} note={s['note']}")


def serve_cmd(stage: str, host: str, port: int):
    # Lazy import so CLI works even if server deps aren’t used
    import uvicorn
    from .server import create_app

    app = create_app(stage=stage)
    uvicorn.run(app, host=host, port=port)


def main():
    parser = argparse.ArgumentParser(prog="foundryml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run an experiment from a YAML config")
    run.add_argument("--config", required=True, help="Path to YAML config")

    lb = sub.add_parser("leaderboard", help="Train multiple models and pick the best")
    lb.add_argument("--config", required=True, help="Path to YAML config")
    lb.add_argument("--models", default="linear,random_forest", help="Comma-separated list")

    pred = sub.add_parser("predict", help="Predict using a saved model")
    pred.add_argument("--run-id", help="Run ID (recommended)")
    pred.add_argument("--model", help="Path to model.joblib (manual mode)")
    pred_group = pred.add_mutually_exclusive_group(required=True)
    pred_group.add_argument("--row", help='Single row JSON string, e.g. \'{"a":1,"b":"x"}\'')
    pred_group.add_argument("--csv", help="CSV path to score")
    pred.add_argument("--out", help="Output CSV path (only used with --csv)")

    sch = sub.add_parser("schema", help="Print required columns + example JSON for predict")
    sch.add_argument("--run-id", required=True, help="Run ID")

    doc = sub.add_parser("doctor", help="Dataset health checks")
    doc.add_argument("--config", required=True, help="Path to YAML config")

    exp = sub.add_parser("explain", help="Generate feature importance / coefficients report")
    exp.add_argument("--run-id", required=True, help="Run ID")
    exp.add_argument("--top-k", type=int, default=30, help="Top features to display")

    runs = sub.add_parser("runs", help="List runs from the registry")
    runs.add_argument("--limit", type=int, default=20)

    prom = sub.add_parser("promote", help="Promote a run to a stage (e.g., prod)")
    prom.add_argument("--stage", default="prod")
    prom.add_argument("--run-id", required=True)
    prom.add_argument("--note", default=None)

    stg = sub.add_parser("stage", help="Show stage pointer (e.g., prod -> run_id)")
    stg.add_argument("--stage", default="prod")

    srv = sub.add_parser("serve", help="Serve the promoted stage via FastAPI")
    srv.add_argument("--stage", default="prod")
    srv.add_argument("--host", default="0.0.0.0")
    srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.cmd == "run":
        run_from_config(args.config)
    elif args.cmd == "leaderboard":
        leaderboard_from_config(args.config, args.models)
    elif args.cmd == "predict":
        predict_cmd(args.run_id, args.model, args.row, args.csv, args.out)
    elif args.cmd == "schema":
        print_schema(args.run_id)
    elif args.cmd == "doctor":
        doctor_cmd(args.config)
    elif args.cmd == "explain":
        path = explain_run(args.run_id, top_k=args.top_k)
        print(f"✅ Wrote explanation report: {path}")
    elif args.cmd == "runs":
        runs_cmd(args.limit)
    elif args.cmd == "promote":
        promote_cmd(args.stage, args.run_id, args.note)
    elif args.cmd == "stage":
        stage_cmd(args.stage)
    elif args.cmd == "serve":
        serve_cmd(args.stage, args.host, args.port)


if __name__ == "__main__":
    main()
