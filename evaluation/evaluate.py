"""Comprehensive model evaluation, generalization, and subgroup analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

LABEL_TEXT = {0: "Unsuitable", 1: "Partially Suitable", 2: "Suitable"}


def diagnose_fit_regime(train_f1: float, cv_f1: float, test_f1: float) -> str:
    """Classify model fit behavior (overfitting / underfitting / balanced generalization)."""
    gap = train_f1 - test_f1
    if cv_f1 < 0.55 and train_f1 < 0.60:
        return "Underfitting (high bias; model fails to capture suitability patterns)"
    if gap > 0.08:
        return f"Mild/Moderate Overfitting (train-test Macro-F1 gap = {gap:+.4f})"
    if gap < -0.05:
        return f"Test variance slightly exceeds train (train-test gap = {gap:+.4f})"
    return f"Well-generalized (train-test Macro-F1 gap = {gap:+.4f}, close CV-test alignment)"


def run_evaluation(
    metadata_path: str | Path = "models/model_metadata.json",
    comparison_csv: str | Path = "results/model_comparison.csv",
    test_predictions_csv: str | Path = "results/test_predictions.csv",
    out_json_path: str | Path = "results/evaluation_report.json",
    out_md_path: str | Path = "results/evaluation_report.md",
) -> dict[str, Any]:
    """Generate full evaluation report with generalization and subgroup breakdowns."""
    with open(metadata_path, encoding="utf-8") as f:
        meta = json.load(f)

    comp_df = pd.read_csv(comparison_csv)
    test_df = pd.read_csv(test_predictions_csv)

    y_true = test_df["actual_label"].astype(int).values
    y_pred = test_df["predicted_label"].astype(int).values

    overall = {
        "selected_model": meta["selected_model"],
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "cv_macro_f1": meta["cv_macro_f1"],
        "cv_macro_f1_std": meta["cv_macro_f1_std"],
        "train_macro_f1": meta["train_macro_f1"],
        "train_test_f1_gap": meta["train_test_f1_gap"],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=["Unsuitable (0)", "Partially Suitable (1)", "Suitable (2)"],
            output_dict=True,
            zero_division=0,
        ),
    }

    # Overfitting / underfitting investigation across all models
    fit_analysis: list[dict[str, Any]] = []
    for _, row in comp_df.iterrows():
        fit_analysis.append({
            "model_name": row["model_name"],
            "train_macro_f1": float(row["train_macro_f1"]),
            "cv_macro_f1": float(row["cv_macro_f1"]),
            "test_macro_f1": float(row["test_macro_f1"]),
            "train_test_gap": float(row["train_test_f1_gap"]),
            "diagnosis": diagnose_fit_regime(
                float(row["train_macro_f1"]),
                float(row["cv_macro_f1"]),
                float(row["test_macro_f1"]),
            ),
        })

    # Subgroup analysis by job_category
    category_metrics: list[dict[str, Any]] = []
    for cat, grp in test_df.groupby("job_category"):
        yt = grp["actual_label"].astype(int).values
        yp = grp["predicted_label"].astype(int).values
        category_metrics.append({
            "job_category": str(cat),
            "support": int(len(grp)),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        })

    # Subgroup analysis by candidate_profile_type
    profile_metrics: list[dict[str, Any]] = []
    for prof, grp in test_df.groupby("candidate_profile_type"):
        yt = grp["actual_label"].astype(int).values
        yp = grp["predicted_label"].astype(int).values
        profile_metrics.append({
            "candidate_profile_type": str(prof),
            "support": int(len(grp)),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        })

    report = {
        "overall": overall,
        "fit_analysis": fit_analysis,
        "category_metrics": sorted(category_metrics, key=lambda x: x["macro_f1"]),
        "profile_metrics": sorted(profile_metrics, key=lambda x: x["accuracy"]),
    }

    Path(out_json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Markdown report
    md: list[str] = [
        "# Model Evaluation & Generalization Report",
        "",
        f"## 1. Selected Final Model: `{overall['selected_model']}`",
        f"- **Test Accuracy**: {overall['accuracy']:.4f}",
        f"- **Test Macro Precision**: {overall['macro_precision']:.4f}",
        f"- **Test Macro Recall**: {overall['macro_recall']:.4f}",
        f"- **Test Macro-F1**: {overall['macro_f1']:.4f}",
        f"- **5-Fold Stratified CV Macro-F1**: {overall['cv_macro_f1']:.4f} ± {overall['cv_macro_f1_std']:.4f}",
        f"- **Train Macro-F1**: {overall['train_macro_f1']:.4f} (Train–Test Gap: {overall['train_test_f1_gap']:+.4f})",
        "",
        "## 2. Model Comparison & Overfitting/Underfitting Investigation",
        "| Model | Train Macro-F1 | CV Macro-F1 | Test Macro-F1 | Test Accuracy | Diagnosis |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for fa in fit_analysis:
        row_match = comp_df[comp_df["model_name"] == fa["model_name"]].iloc[0]
        md.append(
            f"| {fa['model_name']} | {fa['train_macro_f1']:.4f} | {fa['cv_macro_f1']:.4f} | "
            f"{fa['test_macro_f1']:.4f} | {float(row_match['test_accuracy']):.4f} | {fa['diagnosis']} |"
        )

    md.extend([
        "",
        "## 3. Confusion Matrix (Held-Out Test Set)",
        "| Actual \\ Predicted | Unsuitable (0) | Partially Suitable (1) | Suitable (2) |",
        "|---|---:|---:|---:|",
    ])
    cm = overall["confusion_matrix"]
    for idx, name in enumerate(["Unsuitable (0)", "Partially Suitable (1)", "Suitable (2)"]):
        md.append(f"| {name} | {cm[idx][0]} | {cm[idx][1]} | {cm[idx][2]} |")

    md.extend([
        "",
        "## 4. Performance by Job Category",
        "| Job Category | Test Samples | Accuracy | Macro-F1 |",
        "|---|---:|---:|---:|",
    ])
    for cm_row in report["category_metrics"]:
        md.append(
            f"| {cm_row['job_category']} | {cm_row['support']} | {cm_row['accuracy']:.4f} | {cm_row['macro_f1']:.4f} |"
        )

    md.extend([
        "",
        "## 5. Performance by Candidate Profile Type",
        "| Candidate Profile | Test Samples | Accuracy | Macro-F1 |",
        "|---|---:|---:|---:|",
    ])
    for pm_row in report["profile_metrics"]:
        md.append(
            f"| {pm_row['candidate_profile_type']} | {pm_row['support']} | {pm_row['accuracy']:.4f} | {pm_row['macro_f1']:.4f} |"
        )

    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    return report


if __name__ == "__main__":
    rep = run_evaluation()
    print("Evaluation complete:", rep["overall"]["selected_model"], "Macro-F1:", rep["overall"]["macro_f1"])
