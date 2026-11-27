"""Visualization helpers for EDA, model evaluation, and error analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")

LABEL_NAMES = {0: "Unsuitable (0)", 1: "Partially Suitable (1)", 2: "Suitable (2)"}


def plot_class_and_category_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    counts = df["suitability_label"].value_counts().sort_index()
    labels = [LABEL_NAMES[int(k)] for k in counts.index]
    colors = ["#d9534f", "#f0ad4e", "#5cb85c"]
    bars = axes[0].bar(labels, counts.values, color=colors, edgecolor="#333333")
    axes[0].set_title("Ground-Truth Suitability Class Distribution", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Candidate-Job Pairs")
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / len(df)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_ylim(0, max(counts.values) * 1.18)

    ct = pd.crosstab(df["job_category"], df["suitability_label"])
    ct.columns = [LABEL_NAMES.get(c, str(c)) for c in ct.columns]
    ct.plot(kind="barh", stacked=True, ax=axes[1], color=colors, edgecolor="#333333")
    axes[1].set_title("Suitability Distribution by Job Category", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Pairs")
    axes[1].set_ylabel("")
    axes[1].legend(title="Suitability", fontsize=8)

    plt.tight_layout()
    out_path = out_dir / "01_class_and_category_distribution.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_missing_and_quality_audit(raw_df: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    missing_pct = (raw_df.isna().mean() * 100).sort_values(ascending=True)
    missing_pct = missing_pct[missing_pct > 0]
    if missing_pct.empty:
        axes[0].text(0.5, 0.5, "No Missing Values", ha="center", va="center")
    else:
        missing_pct.plot(kind="barh", ax=axes[0], color="#4c72b0", edgecolor="#333333")
        for idx, val in enumerate(missing_pct.values):
            axes[0].text(val + 0.15, idx, f"{val:.2f}%", va="center", fontsize=9)
    axes[0].set_title("Missing Values by Column (Raw Dataset)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Missing Percentage (%)")
    axes[0].set_xlim(0, max(1.0, (missing_pct.max() if not missing_pct.empty else 1.0) * 1.25))

    q_counts = raw_df["record_quality_flag"].value_counts().sort_values(ascending=True)
    q_counts.plot(kind="barh", ax=axes[1], color="#dd8452", edgecolor="#333333")
    for idx, val in enumerate(q_counts.values):
        axes[1].text(val + 10, idx, f"{val}", va="center", fontsize=9)
    axes[1].set_title("Data Quality & Hygiene Audit Counts", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Record Count")
    axes[1].set_xlim(0, q_counts.max() * 1.15)

    plt.tight_layout()
    out_path = out_dir / "02_missing_and_quality_audit.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_top_skills_frequency(resume_skills: pd.Series, jd_skills: pd.Series, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    top_res = resume_skills.head(15).sort_values(ascending=True)
    top_res.plot(kind="barh", ax=axes[0], color="#4c72b0", edgecolor="#333333")
    axes[0].set_title("Top 15 Extracted Skills in Resumes", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Frequency")

    top_jd = jd_skills.head(15).sort_values(ascending=True)
    top_jd.plot(kind="barh", ax=axes[1], color="#55a868", edgecolor="#333333")
    axes[1].set_title("Top 15 Required Skills in Job Descriptions", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Frequency")

    plt.tight_layout()
    out_path = out_dir / "03_top_skills_frequency.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_experience_and_qualification(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    clean_exp = df[df["declared_experience_years"].between(0, 30)].copy()
    clean_exp["suitability_name"] = clean_exp["suitability_label"].map(LABEL_NAMES)
    sns.boxplot(
        data=clean_exp,
        x="suitability_name",
        y="declared_experience_years",
        hue="suitability_name",
        palette=["#d9534f", "#f0ad4e", "#5cb85c"],
        legend=False,
        ax=axes[0],
        order=[LABEL_NAMES[0], LABEL_NAMES[1], LABEL_NAMES[2]],
    )
    axes[0].set_title("Candidate Experience (Clean Records) vs Suitability", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Declared Experience (Years)")

    edu_df = df.dropna(subset=["declared_education"]).copy()
    edu_df["edu_group"] = edu_df["declared_education"].apply(
        lambda s: "PhD" if "PhD" in s else ("Master's/MBA" if ("M." in s or "MBA" in s) else ("Bachelor's" if "B" in s else "Diploma/Assoc."))
    )
    edu_ct = pd.crosstab(edu_df["edu_group"], edu_df["suitability_label"], normalize="index") * 100
    edu_ct.columns = [LABEL_NAMES.get(c, str(c)) for c in edu_ct.columns]
    edu_ct.plot(kind="bar", stacked=True, ax=axes[1], color=["#d9534f", "#f0ad4e", "#5cb85c"], edgecolor="#333333")
    axes[1].set_title("Suitability Share (%) by Candidate Qualification", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Education Group")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(title="Suitability", fontsize=8)

    plt.tight_layout()
    out_path = out_dir / "04_experience_and_qualification_dist.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_skills_vs_suitability(df_enriched: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    df_plot = df_enriched.copy()
    df_plot["suitability_name"] = df_plot["suitability_label"].map(LABEL_NAMES)
    order = [LABEL_NAMES[0], LABEL_NAMES[1], LABEL_NAMES[2]]
    palette = ["#d9534f", "#f0ad4e", "#5cb85c"]

    sns.boxplot(
        data=df_plot,
        x="suitability_name",
        y="mandatory_coverage",
        hue="suitability_name",
        palette=palette,
        legend=False,
        order=order,
        ax=axes[0],
    )
    axes[0].set_title("Mandatory Skill Coverage vs Suitability", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Mandatory Skill Coverage Ratio")

    sns.violinplot(
        data=df_plot,
        x="suitability_name",
        y="canonical_skill_recall",
        hue="suitability_name",
        palette=palette,
        legend=False,
        order=order,
        ax=axes[1],
        inner="quartile",
    )
    axes[1].set_title("Overall Skill Recall vs Suitability", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Canonical Skill Recall")

    plt.tight_layout()
    out_path = out_dir / "05_skills_vs_suitability.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df_enriched: pd.DataFrame, out_dir: Path) -> Path:
    cols = [
        "mandatory_coverage",
        "canonical_skill_recall",
        "canonical_skill_jaccard",
        "total_matched_skill_count",
        "exp_gap",
        "edu_gap",
        "edu_field_match",
        "resume_word_count",
        "suitability_label",
    ]
    corr = df_enriched[cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Feature Correlation Matrix with Suitability Label", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = out_dir / "06_correlation_heatmap.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_model_comparison_and_cm(
    comparison_df: pd.DataFrame,
    cms: dict[str, np.ndarray],
    out_dir: Path,
) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics_melted = comparison_df.melt(
        id_vars="model_name",
        value_vars=["test_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1"],
        var_name="metric",
        value_name="score",
    )
    sns.barplot(data=metrics_melted, x="model_name", y="score", hue="metric", ax=ax)
    ax.set_title("Model Performance Comparison on Held-Out Test Set", fontsize=12, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", rotation=12)
    ax.legend(title="Metric", loc="lower right")
    plt.tight_layout()
    comp_path = out_dir / "07_model_comparison.png"
    fig.savefig(comp_path, dpi=160)
    plt.close(fig)

    n_models = len(cms)
    cols = 2
    rows = int(np.ceil(n_models / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 4.5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    class_ticks = ["Unsuitable", "Partial", "Suitable"]
    for idx, (m_name, cm) in enumerate(cms.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_ticks,
            yticklabels=class_ticks,
            ax=axes_flat[idx],
        )
        axes_flat[idx].set_title(f"Confusion Matrix: {m_name}", fontsize=11, fontweight="bold")
        axes_flat[idx].set_xlabel("Predicted")
        axes_flat[idx].set_ylabel("Actual")
    for j in range(len(cms), len(axes_flat)):
        axes_flat[j].axis("off")

    plt.tight_layout()
    cm_path = out_dir / "08_confusion_matrices.png"
    fig.savefig(cm_path, dpi=160)
    plt.close(fig)
    return comp_path, cm_path
