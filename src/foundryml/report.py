import os
from datetime import datetime

def _md_table(rows: list[dict]) -> str:
    if not rows:
        return "_No rows_"
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = "\n".join("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows)
    return "\n".join([header, sep, body])

def write_run_report(
    report_dir: str,
    run_id: str,
    cfg_dict: dict,
    metrics: dict,
    feature_info: dict,
    leaderboard_rows: list[dict] | None = None,
    best_model: str | None = None,
):
    os.makedirs(report_dir, exist_ok=True)

    lines = []
    lines.append(f"# FoundryML Report")
    lines.append("")
    lines.append(f"**Run ID:** `{run_id}`  ")
    lines.append(f"**Generated:** {datetime.now().isoformat(timespec='seconds')}  ")
    if best_model:
        lines.append(f"**Best model:** `{best_model}`  ")
    lines.append("")

    # Metrics
    lines.append("## Metrics")
    lines.append("")
    lines.append(_md_table([metrics]))
    lines.append("")

    # Leaderboard
    if leaderboard_rows:
        lines.append("## Leaderboard")
        lines.append("")
        lines.append(_md_table(leaderboard_rows))
        lines.append("")

    # Config
    lines.append("## Config")
    lines.append("")
    cfg_rows = [{"key": k, "value": v} for k, v in cfg_dict.items()]
    lines.append(_md_table(cfg_rows))
    lines.append("")

    # Features
    lines.append("## Feature Summary")
    lines.append("")
    lines.append(_md_table([
        {"type": "numeric", "count": len(feature_info.get("numeric", []))},
        {"type": "categorical", "count": len(feature_info.get("categorical", []))},
    ]))
    lines.append("")
    lines.append("### Numeric Features")
    lines.append("")
    lines.append(", ".join(feature_info.get("numeric", [])) or "_None_")
    lines.append("")
    lines.append("### Categorical Features")
    lines.append("")
    lines.append(", ".join(feature_info.get("categorical", [])) or "_None_")
    lines.append("")

    out_path = os.path.join(report_dir, "REPORT.md")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))

    return out_path
