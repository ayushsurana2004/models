"""
FTIR Scoring Pipeline — Main Entry Point
=========================================
Reads your extracted FTIR Excel file, scores every row,
and writes a scored output Excel with per-parameter scores,
total, grade, and improvement suggestions.

Usage:
    python pipeline.py --input ftir_data.xlsx --output ftir_scores.xlsx
    python pipeline.py --input ftir_data.xlsx --output ftir_scores.xlsx --ml  (if models trained)
    python pipeline.py --input ftir_data.xlsx --single 3  (score row index 3 with full breakdown)
"""

import sys
import os
import argparse
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from scorer import score_ftir, get_grade
from ml_scorer import FTIRMLScorer, blend_scores

# ── Column name normalization ─────────────────────────────────────────────────

COLUMN_MAP = {
    "ftir_no"           : ["ftir no", "ftir no.", "ftir number", "ftir_no", "report no"],
    "subject"           : ["subject"],
    "product_model_code": ["product model code", "product model", "model code"],
    "sales_model_code"  : ["sales model code", "sales model"],
    "casual_parts_number": ["casual parts number", "causal parts number", "parts number"],
    "casual_parts_name" : ["casual parts name", "causal parts name", "parts name"],
    "date_registered"   : ["date registered", "registration date"],
    "date_of_incident"  : ["date of incident", "incident date"],
    "date_reported"     : ["date reported", "reported date"],
    "mileage"           : ["mileage", "odometer", "km"],
    "days_used"         : ["days used", "vehicle age days"],
    "customer_complaint": ["customer complaint", "complaint", "customer voice"],
    "reproducibility"   : ["reproducibility"],
    "incident_condition": ["incident condition"],
    "checked_content"   : ["checked content", "diagnosis steps", "distributor diagnosis", "check content"],
    "checked_result"    : ["checked result", "diagnosis result", "check result"],
    "diagnostic_code"   : ["diagnostic code", "dtc", "diag code", "fault code"],
    "repair_status"     : ["repair status", "vehicle repair status"],
    "repair_contents"   : ["repair contents", "repair content", "repair description"],
    "problem_solved"    : ["problem solved", "issue resolved"],
    "attachments"       : ["attachments", "attachment"],
}


def normalise_col(name: str) -> str:
    return name.lower().strip().replace(' ', '_').replace('.', '').replace('-', '_')


def map_columns(df: pd.DataFrame) -> dict:
    """Return mapping from standard key -> DataFrame column name."""
    header_map = {normalise_col(c): c for c in df.columns}
    result = {}
    for std_key, aliases in COLUMN_MAP.items():
        for alias in aliases:
            norm_alias = normalise_col(alias)
            if norm_alias in header_map:
                result[std_key] = header_map[norm_alias]
                break
    return result


def get_cell(row, col_map: dict, key: str) -> str:
    col = col_map.get(key)
    if col is None:
        return ""
    val = row.get(col, "")
    return "" if pd.isna(val) else str(val).strip()


# ── Single row to dict ────────────────────────────────────────────────────────

def row_to_dict(row, col_map: dict) -> dict:
    return {
        "ftir_no"          : get_cell(row, col_map, "ftir_no"),
        "subject"          : get_cell(row, col_map, "subject"),
        "customer_complaint": get_cell(row, col_map, "customer_complaint"),
        "checked_content"  : get_cell(row, col_map, "checked_content"),
        "checked_result"   : get_cell(row, col_map, "checked_result"),
        "repair_status"    : get_cell(row, col_map, "repair_status"),
        "repair_contents"  : get_cell(row, col_map, "repair_contents"),
        "problem_solved"   : get_cell(row, col_map, "problem_solved"),
        "attachments"      : get_cell(row, col_map, "attachments"),
        "product_model_code": get_cell(row, col_map, "product_model_code"),
        "mileage"          : get_cell(row, col_map, "mileage"),
        "diagnostic_code"  : get_cell(row, col_map, "diagnostic_code"),
    }


# ── Print detailed breakdown for single row ───────────────────────────────────

def print_detailed(result: dict):
    print("\n" + "═"*60)
    print(f"  FTIR: {result['ftir_no']}")
    print(f"  TOTAL: {result['total']}/100   GRADE: {result['grade']}")
    print("═"*60)

    params = [
        ("Subject",              "subject_detail",    20),
        ("Customer Complaint",   "complaint_detail",  25),
        ("Distributor Diagnosis","diagnosis_detail",  25),
        ("Vehicle Repair Status","repair_detail",     20),
        ("Attachments",          "attachment_detail", 10),
    ]

    for label, key, max_score in params:
        d = result[key]
        bar_filled = int((d["score"] / max_score) * 20)
        bar = "█" * bar_filled + "░" * (20 - bar_filled)
        print(f"\n  {label}")
        print(f"  Score: {d['score']}/{max_score}  [{bar}]")
        for desc, pts in d.get("breakdown", []):
            marker = "✓" if pts > 0 else "✗"
            print(f"    {marker} {desc}  (+{pts})")
        if d.get("keywords_found"):
            print(f"    Found: {', '.join(d['keywords_found'])}")
        if d.get("keywords_missing"):
            print(f"    Missing: {', '.join(d['keywords_missing'])}")

    print("\n  SUGGESTIONS:")
    for i, s in enumerate(result["suggestions"], 1):
        print(f"    {i}. {s}")
    print()


# ── Score all rows, return DataFrame ─────────────────────────────────────────

def score_all(df: pd.DataFrame, col_map: dict,
              ml_scorer: FTIRMLScorer = None,
              ml_weight: float = 0.4) -> pd.DataFrame:

    records = []
    total_rows = len(df)

    for idx, row in df.iterrows():
        if idx % 50 == 0:
            print(f"  Scoring row {idx+1}/{total_rows}...")

        data = row_to_dict(row, col_map)
        rule_result = score_ftir(data)

        # ML blend if models are available
        if ml_scorer:
            for param, text_key, detail_key, max_pts in [
                ("subject",   "subject",           "subject_detail",   20),
                ("complaint", "customer_complaint", "complaint_detail", 25),
                ("diagnosis", "checked_content",    "diagnosis_detail", 25),
                ("repair",    "repair_contents",    "repair_detail",    20),
            ]:
                if ml_scorer.is_trained(param):
                    text  = data.get(text_key, "")
                    proba = ml_scorer.predict_proba(text, param)
                    ml_s  = ml_scorer.predict_score(text, param)
                    conf  = max(proba.values()) if proba and isinstance(proba, dict) else 0.5
                    blended = blend_scores(
                        rule_result[f"{param}_score" if param != "repair" else "repair_score"],
                        ml_s, conf, ml_weight
                    )
                    key = f"{param}_score" if param != "repair" else "repair_score"
                    rule_result[key] = blended

            # Recalculate total after blending
            rule_result["total"] = (
                rule_result["subject_score"] +
                rule_result["complaint_score"] +
                rule_result["diagnosis_score"] +
                rule_result["repair_score"] +
                rule_result["attachment_score"]
            )
            rule_result["grade"] = get_grade(rule_result["total"])

        records.append({
            "FTIR No."          : rule_result["ftir_no"],
            "Subject Score"     : rule_result["subject_score"],
            "Complaint Score"   : rule_result["complaint_score"],
            "Diagnosis Score"   : rule_result["diagnosis_score"],
            "Repair Score"      : rule_result["repair_score"],
            "Attachment Score"  : rule_result["attachment_score"],
            "Total Score"       : rule_result["total"],
            "Grade"             : rule_result["grade"],
            "Suggestions"       : " | ".join(rule_result["suggestions"]),
            "Subject Keywords"  : ", ".join(rule_result["subject_detail"].get("keywords_found", [])),
            "Complaint Keywords": ", ".join(rule_result["complaint_detail"].get("keywords_found", [])),
            "Diagnosis Keywords": ", ".join(rule_result["diagnosis_detail"].get("keywords_found", [])),
            "Subject Missing"   : ", ".join(rule_result["subject_detail"].get("keywords_missing", [])),
            "Complaint Missing" : ", ".join(rule_result["complaint_detail"].get("keywords_missing", [])),
            "Diagnosis Missing" : ", ".join(rule_result["diagnosis_detail"].get("keywords_missing", [])),
        })

    return pd.DataFrame(records)


# ── Write output Excel with color coding ─────────────────────────────────────

def write_output(scored_df: pd.DataFrame, path: str):
    try:
        from openpyxl import load_workbook
        from openpyxl.styles import PatternFill, Font, Alignment
        from openpyxl.utils import get_column_letter

        scored_df.to_excel(path, index=False, engine='openpyxl')
        wb = load_workbook(path)
        ws = wb.active

        GREEN  = PatternFill("solid", fgColor="C6EFCE")
        YELLOW = PatternFill("solid", fgColor="FFEB9C")
        RED    = PatternFill("solid", fgColor="FFC7CE")
        HEADER = PatternFill("solid", fgColor="1F4E79")

        # Style header row
        for cell in ws[1]:
            cell.fill = HEADER
            cell.font = Font(color="FFFFFF", bold=True, size=10)
            cell.alignment = Alignment(horizontal="center", wrap_text=True)

        # Find Grade and Total columns
        headers = [ws.cell(1, c).value for c in range(1, ws.max_column+1)]
        grade_col = headers.index("Grade") + 1 if "Grade" in headers else None
        total_col = headers.index("Total Score") + 1 if "Total Score" in headers else None

        for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
            grade_cell = row[grade_col-1] if grade_col else None
            total_cell = row[total_col-1] if total_col else None

            if grade_cell:
                grade = grade_cell.value
                fill = GREEN if grade == "A" else YELLOW if grade == "B" else RED
                grade_cell.fill = fill
                if total_cell:
                    total_cell.fill = fill

        # Auto-width columns
        for col_idx in range(1, ws.max_column+1):
            col_letter = get_column_letter(col_idx)
            max_len = max(
                (len(str(ws.cell(r, col_idx).value or "")) for r in range(1, min(ws.max_row+1, 50))),
                default=10
            )
            ws.column_dimensions[col_letter].width = min(max_len + 4, 40)

        # Freeze top row
        ws.freeze_panes = "A2"
        wb.save(path)
        print(f"  Color-coded output saved: {path}")

    except ImportError:
        scored_df.to_excel(path, index=False)
        print(f"  Output saved (no color): {path}")


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="FTIR Quality Scoring Pipeline")
    parser.add_argument("--input",  "-i", required=True, help="Input Excel file path")
    parser.add_argument("--output", "-o", default="ftir_scores.xlsx", help="Output Excel file path")
    parser.add_argument("--ml",     action="store_true", help="Use trained ML models if available")
    parser.add_argument("--single", "-s", type=int, default=None, help="Score single row (0-indexed) with full breakdown")
    args = parser.parse_args()

    print(f"\nFTIR Scoring Pipeline")
    print(f"  Input  : {args.input}")
    print(f"  Output : {args.output}")
    print(f"  ML mode: {'ON' if args.ml else 'OFF (rule-based only)'}\n")

    # Load Excel
    df = pd.read_excel(args.input)
    col_map = map_columns(df)
    print(f"  Loaded {len(df)} rows")
    print(f"  Mapped columns: {list(col_map.keys())}\n")

    # Load ML models if requested
    ml_scorer = None
    if args.ml:
        ml_scorer = FTIRMLScorer()
        ml_scorer.load_models()

    # Single row mode
    if args.single is not None:
        idx = args.single
        if idx >= len(df):
            print(f"Row {idx} not found. File has {len(df)} rows.")
            return
        row = df.iloc[idx]
        data = row_to_dict(row, col_map)
        result = score_ftir(data)
        print_detailed(result)
        return

    # Batch mode
    print("  Scoring all rows...")
    scored_df = score_all(df, col_map, ml_scorer)
    write_output(scored_df, args.output)

    # Summary stats
    print(f"\n  SCORING SUMMARY")
    print(f"  Total rows scored : {len(scored_df)}")
    print(f"  Grade A (>=85)    : {(scored_df['Grade']=='A').sum()}")
    print(f"  Grade B (60-84)   : {(scored_df['Grade']=='B').sum()}")
    print(f"  Grade C (<60)     : {(scored_df['Grade']=='C').sum()}")
    print(f"  Average score     : {scored_df['Total Score'].mean():.1f}/100")
    print(f"\n  Done. Output: {args.output}\n")


if __name__ == "__main__":
    main()
