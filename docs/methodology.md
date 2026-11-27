# System Architecture & Methodology

## 1. End-to-End Architecture

```text
Resume (Text / PDF via PyMuPDF + pypdf fallback) + Job Description
        │
        ▼
[1. NLP Preprocessing & Entity Extraction]  (preprocessing/text_preprocessing.py)
  ├─ Unicode NFKC normalization, PII stripping (email/URL/phone), tech-token preservation
  ├─ Canonical skill extraction (70+ technical & soft skills + synonym mapping)
  ├─ Open-vocabulary unseen skill extraction (JD requirement headers, acronyms, CamelCase)
  ├─ Experience extraction (ranges, single values, months, non-overlapping date intervals; missing != 0)
  ├─ Qualification extraction (Diploma/Bachelor/Master/PhD + education fields)
  └─ Mandatory vs Preferred JD clause parsing
        │
        ▼
[2. Leakage-Free Feature Engineering Pipeline] (preprocessing/feature_engineering.py)
  ├─ Word 1-2 gram TF-IDF + Cosine Similarity          (fit ONLY on X_train inside Pipeline/CV)
  ├─ Char_wb 3-5 gram TF-IDF + Cosine Similarity       (generalizes to unseen variants)
  ├─ Joint TruncatedSVD (12 components) LSA similarity + |res_lsa - jd_lsa|
  ├─ Mandatory coverage, canonical recall/Jaccard, soft & unseen skill coverage
  ├─ Experience & education gaps + explicit missingness indicators (resume_exp_missing, resume_edu_missing)
  └─ SimpleImputer(median) + StandardScaler            (fit ONLY on X_train inside Pipeline/CV)
        │
        ▼
[3. Model Training, Selection & Persistence] (train.py)
  ├─ Stratified 80/20 split (1,152 train / 288 test) on deduplicated 1,440 pairs
  ├─ 5-Fold Stratified GridSearchCV scored by Macro-F1 (Dummy, LR, RF, SVM, HistGradientBoosting)
  └─ Best CV Macro-F1 pipeline saved via Joblib -> models/best_model.joblib
        │
        ▼
[4. Inference & Explainability API + Streamlit UI] (predict.py, app.py)
  ├─ Matching Score = 100 * (0.0 * P(Unsuitable) + 0.5 * P(Partial) + 1.0 * P(Suitable))
  ├─ Matched skills, missing mandatory requirements, experience & qualification assessments
  └─ Uncalibrated confidence details + explicit information limitations
```

## 2. Leakage Prevention Guarantees
1. **Strict Text-Only Input Matrix**: Models receive only `["resume_text", "job_description"]`. Synthetic metadata columns (`job_role`, `mandatory_skills_count`, `candidate_profile_type`, etc.) are retained strictly for EDA and post-hoc subgroup evaluation.
2. **Pipeline-Scoped Vectorization & Scaling**: `PairFeatureExtractor` fits `TfidfVectorizer` (word & char), `TruncatedSVD`, `SimpleImputer`, and `StandardScaler` inside `sklearn.pipeline.Pipeline` during `GridSearchCV` so validation/test folds never influence IDF weights, LSA axes, medians, or scaling factors.
3. **Deduplication Before Split**: Exact `(resume_text, job_description)` duplicates (45 pairs) and placeholder `"N/A"` records (7 pairs) are removed before `train_test_split`, preventing train-test leakage via duplicate pairs.

## 3. Matching Score Formula & Confidence Disclosure
Given the fitted pipeline's predicted probability vector $[P_0, P_1, P_2]$ for `(Unsuitable, Partially Suitable, Suitable)`:
$$\text{matching\_score} = \text{round}\big(100 \times (0.0 \cdot P_0 + 0.5 \cdot P_1 + 1.0 \cdot P_2),\ 1\big)$$

- **Why this formula**: It maps the ordered 3-class probability simplex smoothly onto `[0, 100]` while preserving ordinal expectation.
- **Calibration Disclosure**: Because tree ensembles and SVMs produce uncalibrated relative scores unless explicitly calibrated on real hiring outcomes—and because this model was trained on synthetic data (`SEED=42`)—`matching_score` and `class_probabilities` must **not** be interpreted as true real-world hiring probabilities.

## 4. Handling Missing Information vs Confirmed Mismatches
- **Experience**: If no explicit duration or date span is found, `experience_years` remains `None` (flagged via `resume_exp_missing = 1`), rather than `0.0`. Only explicit entry-level/fresher cues map to `0.0`.
- **Education**: Absence of a degree keyword leaves `education_level = None` (`resume_edu_missing = 1`), surfaced in `information_limitations` as *unverified* rather than a confirmed mismatch.
- **Unseen Skills**: `extract_unseen_skill_candidates()` parses JD requirement headers and proper nouns/acronyms dynamically, matching them via normalized boundary + punctuation-stripped + high-ratio (`>=0.90`) fuzzy matching without requiring retraining.
