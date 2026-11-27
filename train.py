"""Model training, hyperparameter tuning, and comparison pipeline.

Trains and validates Dummy Classifier (baseline), Logistic Regression, Random Forest,
Support Vector Machine (SVC), and HistGradientBoostingClassifier using strictly
leakage-free Stratified 5-Fold Cross-Validation scored by Macro-F1, then fits
complete end-to-end sklearn Pipelines (raw text -> prediction) on X_train.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from analysis.eda import clean_dataset_for_modeling
from analysis.visualizations import plot_model_comparison_and_cm
from preprocessing.feature_engineering import PairFeatureExtractor

SEED = 42


def train_and_select_model(
    dataset_path: str | Path = "dataset/resume_job_dataset.csv",
    model_path: str | Path = "models/best_model.joblib",
    metadata_path: str | Path = "models/model_metadata.json",
    results_dir: str | Path = "results",
) -> dict[str, Any]:
    """Run leakage-free stratified training, CV tuning, comparison, and persistence."""
    raw_df = pd.read_csv(dataset_path)
    clean_df, cleaning_stats = clean_dataset_for_modeling(raw_df)

    # Strictly use ONLY text columns as model inputs (zero metadata leakage)
    X = clean_df[["resume_text", "job_description"]].copy()
    y = clean_df["suitability_label"].astype(int).copy()

    indices = np.arange(len(clean_df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=y,
        random_state=SEED,
    )

    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    test_meta = clean_df.iloc[test_idx].reset_index(drop=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Precompute strictly leakage-free CV fold matrices (TF-IDF/SVD/Scaler fit on tr_idx only)
    print("Extracting leakage-free 5-fold CV feature matrices...", flush=True)
    fe_params = {"max_word_features": 1800, "max_char_features": 1800, "lsa_components": 12}
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for fold_i, (tr_i, va_i) in enumerate(cv.split(X_train, y_train), start=1):
        fe_fold = PairFeatureExtractor(**fe_params)
        X_tr_f = fe_fold.fit_transform(X_train.iloc[tr_i], y_train.iloc[tr_i])
        X_va_f = fe_fold.transform(X_train.iloc[va_i])
        fold_cache.append((
            X_tr_f,
            y_train.iloc[tr_i].to_numpy(),
            X_va_f,
            y_train.iloc[va_i].to_numpy(),
        ))
        print(f"  Prepared fold {fold_i}/5", flush=True)

    model_specs: list[tuple[str, Any, dict[str, list[Any]]]] = [
        (
            "Dummy Classifier (Baseline)",
            DummyClassifier(random_state=SEED),
            {"strategy": ["most_frequent", "stratified"]},
        ),
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1500, random_state=SEED),
            {
                "C": [0.25, 1.0, 3.0],
                "class_weight": [None, "balanced"],
            },
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {
                "n_estimators": [150, 300],
                "max_depth": [8, 14, None],
                "class_weight": [None, "balanced"],
            },
        ),
        (
            "Support Vector Machine",
            SVC(probability=True, random_state=SEED),
            {
                "C": [0.5, 1.5, 4.0],
                "kernel": ["rbf", "linear"],
                "class_weight": [None, "balanced"],
            },
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(random_state=SEED),
            {
                "max_iter": [120, 220],
                "learning_rate": [0.05, 0.1],
                "max_depth": [4, 6],
            },
        ),
    ]

    # Fit shared full-train feature extractor once for fast final evaluation of X_train/X_test,
    # while wrapping each winning estimator inside an end-to-end Pipeline for persistence.
    full_fe = PairFeatureExtractor(**fe_params)
    X_train_full = full_fe.fit_transform(X_train, y_train)
    X_test_full = full_fe.transform(X_test)
    y_train_arr = y_train.to_numpy()
    y_test_arr = y_test.to_numpy()

    comparison_rows: list[dict[str, Any]] = []
    experiment_rows: list[dict[str, Any]] = []
    confusion_matrices: dict[str, np.ndarray] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    test_pred_store: dict[str, np.ndarray] = {}
    test_proba_store: dict[str, np.ndarray] = {}

    for model_name, base_estimator, param_grid in model_specs:
        candidates = list(ParameterGrid(param_grid))
        model_exp_records: list[dict[str, Any]] = []

        for params in candidates:
            fold_train_f1s: list[float] = []
            fold_val_f1s: list[float] = []
            fold_val_accs: list[float] = []
            fold_times: list[float] = []

            for X_tr_f, y_tr_f, X_va_f, y_va_f in fold_cache:
                est = clone(base_estimator).set_params(**params)
                t0 = time.perf_counter()
                est.fit(X_tr_f, y_tr_f)
                fold_times.append(time.perf_counter() - t0)

                tr_pred = est.predict(X_tr_f)
                va_pred = est.predict(X_va_f)
                fold_train_f1s.append(float(f1_score(y_tr_f, tr_pred, average="macro", zero_division=0)))
                fold_val_f1s.append(float(f1_score(y_va_f, va_pred, average="macro", zero_division=0)))
                fold_val_accs.append(float(accuracy_score(y_va_f, va_pred)))

            model_exp_records.append({
                "model_name": model_name,
                "params_dict": params,
                "params": json.dumps({f"clf__{k}": v for k, v in params.items()}, sort_keys=True),
                "mean_train_macro_f1": round(float(np.mean(fold_train_f1s)), 4),
                "mean_cv_macro_f1": round(float(np.mean(fold_val_f1s)), 4),
                "std_cv_macro_f1": round(float(np.std(fold_val_f1s)), 4),
                "mean_cv_accuracy": round(float(np.mean(fold_val_accs)), 4),
                "mean_fit_time_sec": round(float(np.mean(fold_times)), 4),
            })

        # Rank configs within this model family by CV Macro-F1
        model_exp_records.sort(key=lambda r: (r["mean_cv_macro_f1"], r["mean_cv_accuracy"]), reverse=True)
        for rank_idx, rec in enumerate(model_exp_records, start=1):
            rec_copy = {k: v for k, v in rec.items() if k != "params_dict"}
            rec_copy["rank_cv_macro_f1"] = rank_idx
            experiment_rows.append(rec_copy)

        best_rec = model_exp_records[0]
        best_params = best_rec["params_dict"]

        # Fit winning classifier on full training feature matrix & wrap inside end-to-end Pipeline
        best_clf = clone(base_estimator).set_params(**best_params)
        best_clf.fit(X_train_full, y_train_arr)
        end_to_end_pipe = Pipeline([
            ("features", full_fe),
            ("clf", best_clf),
        ])
        fitted_pipelines[model_name] = end_to_end_pipe

        train_pred = best_clf.predict(X_train_full)
        test_pred = best_clf.predict(X_test_full)
        test_proba = best_clf.predict_proba(X_test_full)

        test_pred_store[model_name] = test_pred
        test_proba_store[model_name] = test_proba

        train_macro_f1 = float(f1_score(y_train_arr, train_pred, average="macro", zero_division=0))
        test_acc = float(accuracy_score(y_test_arr, test_pred))
        test_prec = float(precision_score(y_test_arr, test_pred, average="macro", zero_division=0))
        test_rec = float(recall_score(y_test_arr, test_pred, average="macro", zero_division=0))
        test_f1 = float(f1_score(y_test_arr, test_pred, average="macro", zero_division=0))
        test_weighted_f1 = float(f1_score(y_test_arr, test_pred, average="weighted", zero_division=0))

        cm = confusion_matrix(y_test_arr, test_pred, labels=[0, 1, 2])
        confusion_matrices[model_name] = cm

        comparison_rows.append({
            "model_name": model_name,
            "best_params": best_rec["params"],
            "train_macro_f1": round(train_macro_f1, 4),
            "cv_macro_f1": best_rec["mean_cv_macro_f1"],
            "cv_macro_f1_std": best_rec["std_cv_macro_f1"],
            "cv_accuracy": best_rec["mean_cv_accuracy"],
            "test_accuracy": round(test_acc, 4),
            "test_macro_precision": round(test_prec, 4),
            "test_macro_recall": round(test_rec, 4),
            "test_macro_f1": round(test_f1, 4),
            "test_weighted_f1": round(test_weighted_f1, 4),
            "train_test_f1_gap": round(train_macro_f1 - test_f1, 4),
        })
        print(
            f"Finished {model_name}: CV Macro-F1 = {best_rec['mean_cv_macro_f1']:.4f}, "
            f"Test Macro-F1 = {test_f1:.4f}, Test Acc = {test_acc:.4f}",
            flush=True,
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by=["cv_macro_f1", "test_macro_f1"], ascending=False
    ).reset_index(drop=True)
    experiments_df = pd.DataFrame(experiment_rows)

    res_dir = Path(results_dir)
    fig_dir = res_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    comparison_df.to_csv(res_dir / "model_comparison.csv", index=False)
    experiments_df.to_csv(res_dir / "experiment_results.csv", index=False)
    plot_model_comparison_and_cm(comparison_df, confusion_matrices, fig_dir)

    # Select final model by CV Macro-F1 (excluding Dummy baseline)
    non_dummy = comparison_df[~comparison_df["model_name"].str.contains("Dummy")]
    winner_row = non_dummy.iloc[0]
    winner_name = str(winner_row["model_name"])
    winner_pipe = fitted_pipelines[winner_name]

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner_pipe, model_path)

    # Save test predictions & metadata for evaluation/error analysis
    winner_preds = test_pred_store[winner_name]
    winner_probas = test_proba_store[winner_name]
    test_eval_df = test_meta.copy()
    test_eval_df["actual_label"] = y_test_arr
    test_eval_df["predicted_label"] = winner_preds
    test_eval_df["prob_class_0"] = np.round(winner_probas[:, 0], 4)
    test_eval_df["prob_class_1"] = np.round(winner_probas[:, 1], 4)
    test_eval_df["prob_class_2"] = np.round(winner_probas[:, 2], 4)
    test_eval_df.to_csv(res_dir / "test_predictions.csv", index=False)

    winner_report = classification_report(
        y_test_arr,
        winner_preds,
        labels=[0, 1, 2],
        target_names=["Unsuitable (0)", "Partially Suitable (1)", "Suitable (2)"],
        output_dict=True,
        zero_division=0,
    )

    metadata = {
        "selected_model": winner_name,
        "selection_criterion": "Highest 5-fold Stratified CV Macro-F1 (non-baseline)",
        "best_params": json.loads(str(winner_row["best_params"])),
        "cv_macro_f1": float(winner_row["cv_macro_f1"]),
        "cv_macro_f1_std": float(winner_row["cv_macro_f1_std"]),
        "test_accuracy": float(winner_row["test_accuracy"]),
        "test_macro_precision": float(winner_row["test_macro_precision"]),
        "test_macro_recall": float(winner_row["test_macro_recall"]),
        "test_macro_f1": float(winner_row["test_macro_f1"]),
        "train_macro_f1": float(winner_row["train_macro_f1"]),
        "train_test_f1_gap": float(winner_row["train_test_f1_gap"]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cleaning_stats": cleaning_stats,
        "classification_report": winner_report,
        "confusion_matrix": confusion_matrices[winner_name].tolist(),
        "random_seed": SEED,
        "synthetic_data_disclosure": (
            "Model trained and validated on synthetic data (SEED=42); "
            "metrics do not establish real-world hiring performance."
        ),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    meta = train_and_select_model()
    print("Selected Model:", meta["selected_model"])
    print(f"CV Macro-F1: {meta['cv_macro_f1']:.4f} ± {meta['cv_macro_f1_std']:.4f}")
    print(f"Test Macro-F1: {meta['test_macro_f1']:.4f} | Test Accuracy: {meta['test_accuracy']:.4f}")
