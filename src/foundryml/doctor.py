import pandas as pd
import numpy as np
from .cleaning import clean_numeric_target

def _pct(x: float) -> str:
    return f"{x*100:.2f}%"

def doctor_report(df: pd.DataFrame, target_col: str, max_cardinality: int = 300) -> dict:
    out = {}
    out["shape"] = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}

    # Missingness
    miss = df.isna().mean().sort_values(ascending=False)
    out["top_missing"] = [{"column": c, "missing_pct": float(miss[c])} for c in miss.head(15).index]

    # Cardinality
    nunique = df.nunique(dropna=True).sort_values(ascending=False)
    high_card = [c for c in df.columns if nunique.get(c, 0) > max_cardinality]
    out["high_cardinality_cols"] = [{"column": c, "nunique": int(nunique[c])} for c in high_card[:30]]

    # Target health
    if target_col in df.columns:
        y_raw = df[target_col]
        y = clean_numeric_target(y_raw)
        out["target"] = {
            "exists": True,
            "missing_pct": float(y.isna().mean()),
            "parsed_ok_pct": float((~y.isna()).mean()),
            "min": float(np.nanmin(y.values)) if (~y.isna()).any() else None,
            "max": float(np.nanmax(y.values)) if (~y.isna()).any() else None,
            "median": float(np.nanmedian(y.values)) if (~y.isna()).any() else None,
        }
        # crude skew indicator
        if (~y.isna()).sum() > 10:
            out["target"]["p95"] = float(np.nanpercentile(y.values, 95))
            out["target"]["p99"] = float(np.nanpercentile(y.values, 99))
    else:
        out["target"] = {"exists": False}

    # Potential leakage / junk columns
    suspicious = []
    t = target_col.lower()
    for c in df.columns:
        cl = c.lower()
        if c == target_col:
            continue
        if "id" == cl or cl.endswith("_id") or cl in {"id", "host id", "host_id"}:
            suspicious.append({"column": c, "reason": "id-like column"})
        if t in cl:
            suspicious.append({"column": c, "reason": "contains target name (possible leakage)"})
        if cl in {"name", "description", "host name", "host_name"}:
            suspicious.append({"column": c, "reason": "free-text / high cardinality"})
    out["suspicious_cols"] = suspicious[:30]

    return out

def print_doctor_summary(rep: dict):
    print("\n🩺 FoundryML Doctor Report")
    print("Rows:", rep["shape"]["rows"], "Cols:", rep["shape"]["cols"])

    print("\nTop missing columns:")
    for r in rep["top_missing"][:10]:
        print(f"  - {r['column']}: {_pct(r['missing_pct'])}")

    print("\nHigh-cardinality columns (top):")
    if rep["high_cardinality_cols"]:
        for r in rep["high_cardinality_cols"][:10]:
            print(f"  - {r['column']}: {r['nunique']}")
    else:
        print("  (none above threshold)")

    print("\nTarget health:")
    tgt = rep["target"]
    if tgt.get("exists"):
        print("  - parsed_ok:", _pct(tgt["parsed_ok_pct"]))
        print("  - missing:", _pct(tgt["missing_pct"]))
        print("  - min/median/max:", tgt["min"], tgt["median"], tgt["max"])
        if "p99" in tgt:
            print("  - p95/p99:", tgt["p95"], tgt["p99"])
    else:
        print("  - target column not found")

    print("\nSuspicious columns (possible leakage/junk):")
    if rep["suspicious_cols"]:
        for r in rep["suspicious_cols"][:12]:
            print(f"  - {r['column']}: {r['reason']}")
    else:
        print("  (none detected)")
