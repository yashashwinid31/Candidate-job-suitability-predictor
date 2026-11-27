# Intelligent Candidate–Job Suitability Prediction System

An end-to-end Machine Learning and NLP application for evaluating candidate–job suitability across technical and non-technical roles, built for the **CampusPe AI/ML Internship Technical Assignment**.

> **Synthetic Data Disclosure**: The training and evaluation dataset (`dataset/resume_job_dataset.csv`) is synthetically generated with a fixed random seed (`SEED=42`). Reported metrics validate pipeline integrity, leakage-free modeling, and relative model behavior, and **do not establish real-world hiring performance**. Matching scores are derived from uncalibrated classifier probabilities and do not represent true hiring probabilities.

---

## 1. Problem Statement & Objectives

Automated resume screening tools frequently fail by relying on brittle keyword matching, misclassifying missing resume sections as lack of capability, breaking on unfamiliar tools/job titles, or leaking validation data during feature engineering.

This system addresses those gaps by combining structured NLP entity extraction, open-vocabulary requirement matching, leakage-free TF-IDF/LSA feature engineering, and supervised ML classification to:
- Evaluate candidate suitability across **technical and non-technical** job descriptions.
- Categorize pairs into **3 classes**: `0 – Unsuitable`, `1 – Partially Suitable`, `2 – Suitable` alongside a continuous `0–100` matching score.
- Identify **matched skills** (including synonyms and unseen tools) and **missing mandatory requirements**.
- Explicitly separate **missing/unverified information** from **confirmed mismatches**.
- Explain every prediction transparently with confidence metrics and limitations.

---

## 2. Technology Stack

- **Language**: Python 3.13
- **Data & Numerics**: Pandas, NumPy, SciPy
- **NLP & ML**: scikit-learn (`TfidfVectorizer`, `TruncatedSVD`, `Pipeline`, `GridSearchCV`, `StratifiedKFold`, `LogisticRegression`, `RandomForestClassifier`, `SVC`, `HistGradientBoostingClassifier`, `DummyClassifier`), Joblib
- **PDF Extraction**: PyMuPDF (`fitz`) with automatic pure-Python `pypdf` fallback
- **Visualization**: Matplotlib, Seaborn
- **Web UI & Testing**: Streamlit, Pytest

---

## 3. Project Structure

```text
CampusPe_AI_ML/
├── app.py                              # Streamlit interactive web application
├── predict.py                          # Callable predict(resume, job_description) & PDF extractor
├── train.py                            # Leakage-free CV training, tuning, & model selection
├── requirements.txt                    # Python dependencies
├── .streamlit/config.toml              # Streamlit native theme configuration
├── dataset/
│   ├── generate_dataset.py             # Reproducible dataset generator (SEED=42)
│   ├── resume_job_dataset.csv          # Generated dataset (1,492 raw / 1,440 clean pairs)
│   └── dataset_documentation.md        # Labeling methodology, hygiene audit, biases
├── preprocessing/
│   ├── text_preprocessing.py           # Cleaning, tokenization, skill/exp/edu/mandatory extractors
│   └── feature_engineering.py          # Leakage-free PairFeatureExtractor & diagnostics
├── analysis/
│   ├── eda.py                          # Complete EDA & statistical audit script
│   └── visualizations.py               # Matplotlib/Seaborn figure generators
├── evaluation/
│   ├── evaluate.py                     # Metrics, generalization, overfitting, subgroup slices
│   └── error_analysis.py               # Root-cause inspection of misclassified/hard cases
├── models/
│   ├── best_model.joblib               # Persisted winning sklearn Pipeline
│   └── model_metadata.json             # Training & validation metadata
├── results/
│   ├── figures/                        # Saved EDA, model comparison, & confusion matrix PNGs
│   ├── eda_report.md                   # EDA summary & findings
│   ├── model_comparison.csv            # Held-out & CV comparison across 5 models
│   ├── experiment_results.csv          # All GridSearchCV hyperparameter configurations
│   ├── evaluation_report.md            # Detailed evaluation & subgroup analysis
│   └── error_analysis_report.md        # 6 analyzed incorrect test predictions
├── docs/
│   ├── methodology.md                  # Architecture, scoring formula, leakage guarantees
│   └── critical_thinking.md            # Answers to all 6 assignment critical-thinking questions
└── tests/
    └── test_prediction.py              # Automated pytest suite (10 test cases)
```

---

## 4. Dataset & EDA Findings

Generated reproducibly via `python dataset/generate_dataset.py` (`SEED=42`) across **10 roles** (`Data Scientist`, `Machine Learning Engineer`, `Backend Software Engineer`, `Frontend Developer`, `Cloud & DevOps Engineer`, `Cybersecurity Analyst`, `Product Manager`, `Financial Analyst`, `Digital Marketing Specialist`, `HR Talent Acquisition Specialist`).

### Key EDA Findings (`results/eda_report.md`)
1. **Mandatory Skill Coverage Strongly Separates Classes**: Mean mandatory coverage rises monotonically from `0.148` (Unsuitable) to `0.545` (Partially Suitable) to `0.827` (Suitable), with Pearson `r = 0.858`.
2. **Data Hygiene Audit Caught Real Defects**: Raw data (`1,492 × 15`) contained `45` duplicate `(resume, JD)` pairs, `91` (`6.10%`) missing experience entries, `103` (`6.90%`) missing education entries, `8` negative experience records, `7` extreme outliers (`>45` years), and `7` placeholder (`N/A`) resumes. Deduplication and filtering yielded `1,440` clean modeling pairs.
3. **Class Proportions**: Cleaned data comprises `371` Unsuitable (`25.76%`), `488` Partially Suitable (`33.89%`), and `581` Suitable (`40.35%`), motivating stratified splitting and Macro-F1 selection.
4. **Experience Alone Is Insufficient**: Suitable candidates average `5.04` years vs `3.36` for Unsuitable, yet experience gap correlation (`r = 0.315`) is far weaker than canonical skill recall (`r = 0.837`) due to domain mismatches.
5. **Cross-Functional Skills Are Widespread**: Top required skills across roles span both technical and non-technical staples (`communication`, `python`, `git`, `stakeholder management`, `sql`).
6. **Outlier & Sparsity Checks**: IQR analysis identified `7` raw experience outliers (upper fence `12.0`) and `34` resume word-count outliers, motivating missingness indicators and feature scaling.

All 8 figures are saved in `results/figures/`.

---

## 5. Feature Engineering & ML Models

`PairFeatureExtractor` (in `preprocessing/feature_engineering.py`) fits strictly inside `sklearn.pipeline.Pipeline` during `train_test_split` (`80/20` stratified: `1,152` train / `288` test) and `StratifiedKFold(n_splits=5)` `GridSearchCV`:
- **Lexical & Semantic Similarity**: Word 1–2 gram TF-IDF cosine, character 3–5 gram TF-IDF cosine, and 12-component joint `TruncatedSVD` (LSA) cosine + absolute latent differences.
- **Structured Match Signals**: Canonical skill recall/Jaccard, mandatory skill coverage & missing count, soft skill coverage, open-vocabulary unseen skill coverage, experience/education gaps, field match, and explicit missingness flags (`resume_exp_missing`, `resume_edu_missing`, `resume_is_sparse`).

### Model Comparison (`results/model_comparison.csv`)

| Model | Train Macro-F1 | 5-Fold CV Macro-F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro-F1 | Train–Test Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Support Vector Machine (RBF)** *(Selected)* | 0.9021 | **0.8703 ± 0.0282** | **0.9097** | **0.9160** | **0.9053** | **0.9096** | **-0.0075** |
| HistGradientBoosting | 1.0000 | 0.8668 ± 0.0240 | 0.8715 | 0.8726 | 0.8673 | 0.8696 | +0.1304 |
| Random Forest | 0.9990 | 0.8651 ± 0.0185 | 0.8924 | 0.8925 | 0.8883 | 0.8903 | +0.1087 |
| Logistic Regression | 0.8859 | 0.8644 ± 0.0329 | 0.8750 | 0.8772 | 0.8674 | 0.8714 | +0.0145 |
| Dummy Classifier (Baseline) | 0.3397 | 0.3266 ± 0.0260 | 0.3472 | 0.3393 | 0.3413 | 0.3399 | -0.0001 |

`Support Vector Machine` (`C=0.5`, `kernel="rbf"`, `class_weight="balanced"`) was selected automatically by highest 5-fold Stratified CV Macro-F1 (`0.8703 ± 0.0282`), and also achieved the strongest held-out test Macro-F1 (`0.9096`), test accuracy (`0.9097`), and generalization (`-0.0075` train–test gap). All `26 / 288` test errors (`9.03%`) were adjacent-tier confusions with **zero** extreme `Unsuitable <-> Suitable` flips. Six concrete misclassifications are analyzed in `results/error_analysis_report.md`.

---

## 6. Installation & How to Run

### Step 1: Clone & Install Dependencies
```bash
git clone <your-repo-url>
cd CampusPe_AI_ML
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Step 2: Run the Pipeline (Optional — Pre-Trained Artifacts Included)
```bash
python dataset/generate_dataset.py
python -m analysis.eda
python train.py
python -m evaluation.evaluate
python -m evaluation.error_analysis
```

### Step 3: Run Automated Tests
```bash
python -m pytest -v
```

### Step 4: Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Then open the local URL printed in the terminal (default `http://localhost:8501`).

### Step 5: Programmatic Python Usage (`predict.py`)
```python
from predict import predict

result = predict(
    resume="Data Scientist with 4 years of experience in Python, SQL, Machine Learning, Statistics. M.Tech in Data Science.",
    job_description="Hiring Data Scientist. Minimum 3 years experience. Must have Python, SQL, Machine Learning, Statistics. Bachelor's required."
)
print(result["suitability"], result["matching_score"])
```

### Matching Score Calculation
$$\text{matching\_score} = \text{round}\big(100 \times (0.0 \cdot P(\text{Unsuitable}) + 0.5 \cdot P(\text{Partially Suitable}) + 1.0 \cdot P(\text{Suitable})),\ 1\big)$$

---

## 7. Assumptions, Limitations, and AI Tool Usage Disclosure

- **Assumptions**: English-language resumes and job descriptions; text-selectable PDFs for automated extraction.
- **Limitations**: Synthetic training distribution; lexical/LSA features lack deep contextual embeddings; scanned image-only PDFs are detected and flagged cleanly rather than OCR-processed. See `docs/critical_thinking.md` for detailed mitigation strategies.
- **AI Tool Usage Disclosure**: AI coding assistance was used during repository architecture design, code implementation, test authoring, and documentation drafting. All dataset generation, model training, evaluation metrics, error analysis outputs, and automated tests were executed and verified directly on the codebase.
