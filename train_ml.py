"""
ML Training Script
==================
Run this ONCE after you have manually scored at least 50 FTIR reports.

What this does:
  1. Reads your labeled Excel (with manual scores per parameter)
  2. Converts scores to labels (good/partial/poor)
  3. Trains TF-IDF + KNN + SVM per parameter
  4. Saves models to /models/ folder
  5. Prints cross-validation accuracy

Required Excel format (add these columns to your existing data):
  text_subject     : text from Subject field
  score_subject    : manual score 0-20
  text_complaint   : text from Customer Complaint
  score_complaint  : manual score 0-25
  text_diagnosis   : combined Checked Content + Checked Result
  score_diagnosis  : manual score 0-25
  text_repair      : text from Repair Contents
  score_repair     : manual score 0-20

Usage:
  python train_ml.py --data labeled_ftir.xlsx
  python train_ml.py --data labeled_ftir.xlsx --evaluate test_ftir.xlsx
"""

import sys
import os
import argparse
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from ml_scorer import FTIRMLScorer, evaluate_model


def prepare_labeled_excel_from_raw(raw_excel: str, output_excel: str, col_map: dict):
    """
    Helper: If you scored FTIRs in your main Excel (added score columns),
    this extracts the text + score columns into training format.

    col_map example:
      {
        "subject": "subject",
        "complaint": "customer_complaint",
        "diagnosis": "checked_content",   # will be combined with checked_result
        "repair": "repair_contents"
      }
    """
    df = pd.read_excel(raw_excel)
    df.columns = [c.lower().strip().replace(' ', '_') for c in df.columns]

    out = pd.DataFrame()
    out["text_subject"]   = df.get("subject", "")
    out["score_subject"]  = df.get("score_subject", pd.NA)
    out["text_complaint"] = df.get("customer_complaint", "")
    out["score_complaint"]= df.get("score_complaint", pd.NA)

    # Combine content + result for diagnosis
    content = df.get("checked_content", pd.Series([""] * len(df))).fillna("")
    result  = df.get("checked_result",  pd.Series([""] * len(df))).fillna("")
    out["text_diagnosis"]  = content + " " + result
    out["score_diagnosis"] = df.get("score_diagnosis", pd.NA)

    out["text_repair"]  = df.get("repair_contents", "")
    out["score_repair"] = df.get("score_repair", pd.NA)

    # Keep only rows that have at least one manual score
    score_cols = ["score_subject", "score_complaint", "score_diagnosis", "score_repair"]
    out = out[out[score_cols].notna().any(axis=1)]

    out.to_excel(output_excel, index=False)
    print(f"Prepared training file: {output_excel} ({len(out)} rows)")
    return out


def main():
    parser = argparse.ArgumentParser(description="Train ML models for FTIR scoring")
    parser.add_argument("--data",     "-d", required=True, help="Labeled training Excel")
    parser.add_argument("--evaluate", "-e", default=None,  help="Test Excel for evaluation")
    parser.add_argument("--clf",      default="both", choices=["knn", "svm", "both"],
                        help="Classifier type: knn, svm, or both (default: both)")
    parser.add_argument("--min-samples", type=int, default=5,
                        help="Min samples per class (default: 5)")
    args = parser.parse_args()

    print(f"\nFTIR ML Training")
    print(f"  Data        : {args.data}")
    print(f"  Classifier  : {args.clf}")
    print(f"  Min samples : {args.min_samples}\n")

    ml = FTIRMLScorer(clf_type=args.clf)
    ml.train_from_excel(args.data, min_samples_per_class=args.min_samples)

    if args.evaluate:
        print(f"\n  Evaluating on: {args.evaluate}")
        evaluate_model(ml, args.evaluate)

    print("\nTraining complete.")
    print("To use ML scoring, run pipeline.py with --ml flag.\n")


if __name__ == "__main__":
    main()
