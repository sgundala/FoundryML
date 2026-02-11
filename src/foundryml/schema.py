import json
import os

def load_run_schema(run_id: str) -> dict:
    feat_path = os.path.join("reports", run_id, "feature_info.json")
    cols_path = os.path.join("reports", run_id, "feature_columns.json")

    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"Missing: {feat_path}")
    if not os.path.exists(cols_path):
        raise FileNotFoundError(f"Missing: {cols_path}")

    with open(feat_path, "r") as f:
        feat = json.load(f)

    with open(cols_path, "r") as f:
        cols = json.load(f)

    return {
        "numeric": feat.get("numeric", []),
        "categorical": feat.get("categorical", []),
        "feature_columns": cols.get("feature_columns", []),
    }

def make_example_row(schema: dict) -> dict:
    ex = {}
    for c in schema["numeric"]:
        ex[c] = 0
    for c in schema["categorical"]:
        ex[c] = "string"
    return ex

def print_schema(run_id: str):
    schema = load_run_schema(run_id)
    example = make_example_row(schema)

    print("\n✅ FoundryML Schema")
    print("Run ID:", run_id)
    print("\nNumeric columns (fill with numbers):")
    for c in schema["numeric"]:
        print("  -", c)

    print("\nCategorical columns (fill with strings):")
    for c in schema["categorical"]:
        print("  -", c)

    print("\nExample JSON row (copy/paste and edit):")
    print(json.dumps(example, indent=2))
