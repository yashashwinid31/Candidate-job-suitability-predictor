# Model Evaluation & Generalization Report

## 1. Selected Final Model: `Support Vector Machine`
- **Test Accuracy**: 0.9097
- **Test Macro Precision**: 0.9160
- **Test Macro Recall**: 0.9053
- **Test Macro-F1**: 0.9096
- **5-Fold Stratified CV Macro-F1**: 0.8703 ± 0.0282
- **Train Macro-F1**: 0.9021 (Train–Test Gap: -0.0075)

## 2. Model Comparison & Overfitting/Underfitting Investigation
| Model | Train Macro-F1 | CV Macro-F1 | Test Macro-F1 | Test Accuracy | Diagnosis |
|---|---:|---:|---:|---:|---|
| Support Vector Machine | 0.9021 | 0.8703 | 0.9096 | 0.9097 | Well-generalized (train-test Macro-F1 gap = -0.0075, close CV-test alignment) |
| HistGradientBoosting | 1.0000 | 0.8668 | 0.8696 | 0.8715 | Mild/Moderate Overfitting (train-test Macro-F1 gap = +0.1304) |
| Random Forest | 0.9990 | 0.8651 | 0.8903 | 0.8924 | Mild/Moderate Overfitting (train-test Macro-F1 gap = +0.1087) |
| Logistic Regression | 0.8859 | 0.8644 | 0.8714 | 0.8750 | Well-generalized (train-test Macro-F1 gap = +0.0145, close CV-test alignment) |
| Dummy Classifier (Baseline) | 0.3397 | 0.3266 | 0.3399 | 0.3472 | Underfitting (high bias; model fails to capture suitability patterns) |

## 3. Confusion Matrix (Held-Out Test Set)
| Actual \ Predicted | Unsuitable (0) | Partially Suitable (1) | Suitable (2) |
|---|---:|---:|---:|
| Unsuitable (0) | 65 | 9 | 0 |
| Partially Suitable (1) | 2 | 88 | 8 |
| Suitable (2) | 0 | 7 | 109 |

## 4. Performance by Job Category
| Job Category | Test Samples | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Product & Design | 27 | 0.8519 | 0.7196 |
| Data & AI | 54 | 0.8704 | 0.8776 |
| Software Engineering | 62 | 0.8871 | 0.8908 |
| Cloud & Security | 55 | 0.8909 | 0.8935 |
| People & Operations | 28 | 0.9643 | 0.9487 |
| Finance & Operations | 28 | 0.9643 | 0.9619 |
| Marketing & Growth | 34 | 1.0000 | 1.0000 |

## 5. Performance by Candidate Profile Type
| Candidate Profile | Test Samples | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| junior_gap | 43 | 0.8140 | 0.7952 |
| missing_info_match | 29 | 0.8276 | 0.4528 |
| adjacent_partial | 83 | 0.8916 | 0.5653 |
| domain_mismatch | 42 | 0.9286 | 0.5150 |
| over_title_mismatch | 17 | 0.9412 | 0.8172 |
| strong_match | 43 | 1.0000 | 1.0000 |
| synonym_match | 31 | 1.0000 | 1.0000 |
