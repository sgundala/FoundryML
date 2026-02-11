import os
import numpy as np
import joblib

def _get_feature_names(pipe):
    """
    Try to extract feature names from ColumnTransformer + OneHotEncoder.
    Falls back gracefully if sklearn version differs.
    """
    try:
        pre = pipe.named_steps["preprocess"]
        # Newer sklearn
        return list(pre.get_feature_names_out())
    except Exception:
        # Fallback: cannot reliably infer names
        return None

def _write_md(path: str, text: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)

def explain_run(run_id: str, top_k: int = 30) -> str:
    model_path = os.path.join("models", run_id, "model.joblib")
    report_dir = os.path.join("reports", run_id)
    out_path = os.path.join(report_dir, "EXPLAIN.md")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    pipe = joblib.load(model_path)
    model = pipe.named_steps.get("model")

    feature_names = _get_feature_names(pipe)

    lines = []
    lines.append("# FoundryML Explain")
    lines.append("")
    lines.append(f"**Run ID:** `{run_id}`")
    lines.append("")

    if model is None:
        lines.append("Model step not found in pipeline.")
        _write_md(out_path, "\n".join(lines))
        return out_path

    # RandomForest / tree models: feature_importances_
    if hasattr(model, "feature_importances_"):
        importances = np.array(model.feature_importances_, dtype=float)
        idx = np.argsort(importances)[::-1][:top_k]

        lines.append("## Feature Importances")
        lines.append("")
        lines.append("| rank | feature | importance |")
        lines.append("| --- | --- | --- |")

        for rank, i in enumerate(idx, start=1):
            fname = feature_names[i] if feature_names and i < len(feature_names) else f"feature_{i}"
            lines.append(f"| {rank} | {fname} | {importances[i]:.6f} |")

        lines.append("")
        lines.append("> Note: feature names may be one-hot encoded (e.g., `cat__room type_Private room`).")

        _write_md(out_path, "\n".join(lines))
        return out_path

    # Linear models: coef_
    if hasattr(model, "coef_"):
        coef = np.array(model.coef_, dtype=float).ravel()
        idx = np.argsort(np.abs(coef))[::-1][:top_k]

        lines.append("## Top Coefficients (by absolute value)")
        lines.append("")
        lines.append("| rank | feature | coefficient |")
        lines.append("| --- | --- | --- |")

        for rank, i in enumerate(idx, start=1):
            fname = feature_names[i] if feature_names and i < len(feature_names) else f"feature_{i}"
            lines.append(f"| {rank} | {fname} | {coef[i]:.6f} |")

        lines.append("")
        lines.append("> Note: coefficients are in the model’s training target space (may be log-transformed).")

        _write_md(out_path, "\n".join(lines))
        return out_path

    lines.append("No supported explanation method found for this model type.")
    _write_md(out_path, "\n".join(lines))
    return out_path
