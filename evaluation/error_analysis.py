"""Detailed error analysis on misclassified and boundary test predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from preprocessing.feature_engineering import compute_pair_diagnostics

LABEL_NAMES = {0: "Unsuitable (0)", 1: "Partially Suitable (1)", 2: "Suitable (2)"}


def _diagnose_case(row: pd.Series, diag: dict[str, Any]) -> tuple[str, str]:
    """Identify technical root cause and concrete improvement for an error/challenging case."""
    actual = int(row["actual_label"])
    pred = int(row["predicted_label"])
    profile_type = str(row.get("candidate_profile_type", ""))
    missing_mand = diag["missing_mandatory_requirements"]
    limitations = diag["information_limitations"]

    if actual != pred:
        if pred > actual and missing_mand and profile_type in {"domain_mismatch", "over_title_mismatch", "adjacent_partial"}:
            root_cause = (
                f"Overlapping cross-functional/adjacent skills ({', '.join(diag['matched_skills'][:4]) or 'general terms'}) "
                f"and lexical similarity caused the model to over-predict ({pred} vs actual {actual}), "
                f"under-penalizing missing mandatory requirements ({', '.join(missing_mand[:3])})."
            )
            improvement = (
                "Add role-conditional skill weighting and explicit interaction/penalty features between "
                "domain alignment and mandatory requirement coverage."
            )
        elif limitations and (diag["resume_exp_missing"] or diag["resume_edu_missing"]):
            root_cause = (
                "Missing explicit resume metadata (experience years or degree omitted) caused median "
                "imputation to smooth over qualification/experience uncertainty, shifting boundary "
                f"probabilities between adjacent classes (predicted {pred} vs actual {actual})."
            )
            improvement = (
                "Add section-aware confidence calibration and infer seniority cues from project scope "
                "when explicit years or degrees are absent."
            )
        elif pred < actual and (profile_type == "synonym_match" or diag["unseen_skill_coverage"] < 1.0):
            root_cause = (
                "Skill vocabulary shift (synonym variants or emerging/unseen tools in the JD) reduced "
                "lexical overlap relative to the training distribution, pulling the predicted class downward."
            )
            improvement = (
                "Incorporate pretrained sentence-embedding cosine similarity alongside TF-IDF so "
                "semantically equivalent tools align without manual dictionary rules."
            )
        elif abs(actual - pred) == 1 and abs(diag["exp_gap"]) <= 2.5:
            root_cause = (
                "Borderline candidate sitting near the suitability tier threshold (experience gap or partial "
                "mandatory skill coverage amidst otherwise relevant background, compounded by rater boundary ambiguity)."
            )
            improvement = (
                "Use ordinal classification or probability-calibrated margin thresholds and flag "
                "borderline predictions for human review rather than hard discrete flips."
            )
        elif pred < actual:
            root_cause = (
                "Model under-predicted suitability because strict lexical/experience features outweighed "
                "transferable core skills in the candidate profile."
            )
            improvement = (
                "Calibrate class thresholds using cost-sensitive Macro-F1 optimization and richer semantic features."
            )
        else:
            root_cause = (
                f"Surface lexical overlap inflated similarity despite missing mandatory requirement(s) "
                f"({', '.join(missing_mand[:3]) if missing_mand else 'core domain prerequisites'})."
            )
            improvement = (
                "Increase feature penalty for missing mandatory technical requirements and enforce stricter domain consistency."
            )
    else:
        root_cause = (
            "Challenging low-confidence boundary case where predicted probabilities were closely split "
            "between two adjacent classes due to partial mandatory overlap or missing resume sections."
        )
        improvement = (
            "Apply isotonic/Platt probability calibration and flag low-margin predictions explicitly "
            "in the explanation payload."
        )
    return root_cause, improvement


def run_error_analysis(
    test_predictions_csv: str | Path = "results/test_predictions.csv",
    out_json_path: str | Path = "results/error_analysis_cases.json",
    out_md_path: str | Path = "results/error_analysis_report.md",
    min_cases: int = 5,
) -> list[dict[str, Any]]:
    """Inspect misclassifications and boundary cases, saving structured reports."""
    df = pd.read_csv(test_predictions_csv)
    probs = df[["prob_class_0", "prob_class_1", "prob_class_2"]].values
    df["max_prob"] = probs.max(axis=1)
    sorted_probs = np.sort(probs, axis=1)
    df["prob_margin"] = sorted_probs[:, -1] - sorted_probs[:, -2]
    df["is_error"] = df["actual_label"] != df["predicted_label"]

    errors_df = df[df["is_error"]].sort_values(by="max_prob", ascending=False)
    selected_frames = [errors_df.head(max(min_cases, 6))]

    if len(errors_df) < min_cases:
        needed = min_cases - len(errors_df)
        hard_correct = df[~df["is_error"]].sort_values(by="prob_margin", ascending=True).head(needed)
        selected_frames.append(hard_correct)

    chosen = pd.concat(selected_frames, ignore_index=True).head(max(min_cases, min(8, len(errors_df) if len(errors_df) >= min_cases else min_cases)))

    cases: list[dict[str, Any]] = []
    for idx, row in chosen.iterrows():
        resume_txt = str(row["resume_text"])
        jd_txt = str(row["job_description"])
        diag = compute_pair_diagnostics(resume_txt, jd_txt)
        root_cause, improvement = _diagnose_case(row, diag)

        cases.append({
            "case_number": idx + 1,
            "pair_id": str(row["pair_id"]),
            "job_role": str(row["job_role"]),
            "candidate_profile_type": str(row["candidate_profile_type"]),
            "is_misclassification": bool(row["is_error"]),
            "actual_label": LABEL_NAMES[int(row["actual_label"])],
            "predicted_label": LABEL_NAMES[int(row["predicted_label"])],
            "class_probabilities": {
                "Unsuitable (0)": float(row["prob_class_0"]),
                "Partially Suitable (1)": float(row["prob_class_1"]),
                "Suitable (2)": float(row["prob_class_2"]),
            },
            "resume_input": resume_txt,
            "job_description": jd_txt,
            "matched_skills": diag["matched_skills"],
            "missing_mandatory_requirements": diag["missing_mandatory_requirements"],
            "information_limitations": diag["information_limitations"],
            "root_cause": root_cause,
            "proposed_improvement": improvement,
        })

    Path(out_json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2)

    total_errors = int(df["is_error"].sum())
    md_lines = [
        "# Error Analysis & Challenging Cases Report",
        "",
        f"- **Total held-out test samples**: {len(df)}",
        f"- **Total misclassifications**: {total_errors} ({100.0 * total_errors / len(df):.2f}%)",
        f"- **Cases analyzed below**: {len(cases)}",
        "",
    ]
    for c in cases:
        tag = "Incorrect Prediction" if c["is_misclassification"] else "Challenging Boundary Case"
        md_lines.extend([
            f"## Case {c['case_number']}: {c['pair_id']} — {c['job_role']} ({tag})",
            f"- **Profile Type**: `{c['candidate_profile_type']}`",
            f"- **Actual Label**: {c['actual_label']}",
            f"- **Predicted Label**: {c['predicted_label']}",
            f"- **Predicted Probabilities**: {c['class_probabilities']}",
            f"- **Matched Skills**: {', '.join(c['matched_skills']) if c['matched_skills'] else 'None'}",
            f"- **Missing Mandatory Requirements**: {', '.join(c['missing_mandatory_requirements']) if c['missing_mandatory_requirements'] else 'None'}",
            "",
            "**Resume Input:**",
            "```text",
            c["resume_input"],
            "```",
            "",
            "**Job Description:**",
            "```text",
            c["job_description"],
            "```",
            "",
            f"- **Root Cause**: {c['root_cause']}",
            f"- **Proposed Improvement**: {c['proposed_improvement']}",
            "",
        ])

    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    return cases


if __name__ == "__main__":
    analyzed = run_error_analysis()
    print(f"Error analysis complete: documented {len(analyzed)} cases.")
