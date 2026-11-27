# Critical Thinking Analysis — CampusPe AI/ML Assignment

---

## 1. How would you verify whether a model reporting 98% accuracy is reliable?

High accuracy alone is never sufficient evidence of reliability—especially in candidate–job matching where class imbalance, data leakage, and shortcut learning are common:

1. **Check Class Distribution & Per-Class Macro Metrics**: If 90% of screening pairs are Unsuitable, a majority-class classifier scores 90% accuracy with 0.00 recall on Suitable candidates. We evaluate **Macro-F1**, per-class precision/recall, and the full **confusion matrix**. In our project (`results/evaluation_report.md`), the Dummy baseline gets `0.3472` accuracy and `0.3399` Macro-F1, whereas `Support Vector Machine` achieves `0.9097` accuracy and `0.9096` Macro-F1 (`0.9160` macro precision, `0.9053` macro recall).
2. **Audit for Data Leakage & Duplicates**: Duplicate `(resume, JD)` pairs split across train and test inflate accuracy artificially. In our dataset audit (`results/eda_report.md`), we detected and removed **45 duplicate pairs** before splitting, and verified that `TfidfVectorizer`, `TruncatedSVD`, `SimpleImputer`, and `StandardScaler` fit strictly inside each CV fold via `PairFeatureExtractor`.
3. **Compare Train vs. Cross-Validation vs. Test Generalization**: A 98% train score with 82% CV score indicates severe overfitting. In `results/model_comparison.csv`, `HistGradientBoosting` (`1.0000` train vs `0.8668` CV vs `0.8696` test, `+0.1304` gap) and `Random Forest` (`0.9990` train vs `0.8651` CV vs `0.8903` test, `+0.1087` gap) exhibited noticeable overfitting, whereas `Support Vector Machine` (`0.9021` train vs `0.8703` CV vs `0.9096` test, `-0.0075` gap) and `Logistic Regression` (`0.8859` train vs `0.8644` CV vs `0.8714` test, `+0.0145` gap) generalized cleanly without memorizing training noise.
4. **Subgroup & Slice Stress-Testing**: Check whether accuracy holds across job categories and candidate profiles. Our slice evaluation showed `Support Vector Machine` reached `1.0000` Macro-F1 on `Marketing & Growth` and `0.9619` on `Finance & Operations`, but dropped to `0.7196` on `Product & Design` and `0.8140` / `0.8276` accuracy on `junior_gap` / `missing_info_match`.
5. **Adversarial & Out-of-Distribution Testing**: Test paraphrased skills, unseen roles, shuffled formatting, and empty/noisy inputs (covered in `tests/test_prediction.py`). If 98% accuracy collapses on synonym swaps or unseen tools, the model memorized template artifacts rather than suitability semantics.

---

## 2. How would you identify the root cause of incorrect predictions?

We follow a systematic error-decomposition workflow (`evaluation/error_analysis.py` -> `results/error_analysis_report.md`):

1. **Confusion Matrix Pattern Inspection**: Check whether errors are extreme (`Unsuitable <-> Suitable`) or adjacent (`Partially Suitable <-> Suitable/Unsuitable`). In our held-out test set (`288` pairs, `26` errors = `9.03%`), **0 errors** were extreme `0 <-> 2` flips; all `26` errors occurred across adjacent boundaries (`9` `0->1`, `2` `1->0`, `8` `1->2`, `7` `2->1`).
2. **Feature & Diagnostic Decomposition per Error**: For each misclassified sample, compare raw inputs against extracted structured signals (`matched_skills`, `missing_mandatory_requirements`, `exp_gap`, `edu_gap`, `information_limitations`) and model class probabilities.
   - In `PAIR_1317` (Backend Engineer -> Product Manager, `adjacent_partial`), overlapping cross-functional skills (`communication`, `data analysis`, `jira`, `product management`) caused over-prediction (`Partially Suitable`, `P1 = 0.9569`) over `Unsuitable (0)`, under-penalizing missing mandatory requirements (`agile`, `scrum`, `sql`, `stakeholder management`).
   - In `PAIR_0841` (`missing_info_match`), omitted education caused median imputation to smooth over missing credentials, flipping actual `Partially Suitable (1)` to `Suitable (2)` (`P2 = 0.9563`).
   - In `PAIR_0897` (Data Scientist -> Product Manager), shared analytical terms (`data analysis`, `leadership`, `sql`, `stakeholder management`) pushed `Partially Suitable (1)` despite missing `product management`, `agile`, and `scrum`.
3. **Subgroup Error Rate Clustering**: Group errors by `job_category` and `candidate_profile_type` (`results/evaluation_report.md`). Errors concentrated in `junior_gap` (`81.40%` accuracy), `missing_info_match` (`82.76%`), and `adjacent_partial` (`89.16%`), while `strong_match` and `synonym_match` achieved `100.00%`.
4. **Input-Perturbation & Parser Auditing**: Running error analysis on the raw text also surfaced two concrete deterministic parsing bugs—dotted degrees (`B.A.`) being missed and slash tokens (`CI/CD`) splitting into `ci`/`cd`—which we fixed directly in `preprocessing/text_preprocessing.py`.

---

## 3. How would you improve performance without collecting additional data?

1. **Refine Deterministic NLP Parsing**: Error analysis directly uncovered edge cases in dotted degree abbreviations (`B.A.`, `B.S.`), compound slash tokens (`CI/CD`), and unseen requirement phrasing (`Must have ...`). Fixing parsing logic improves downstream feature quality immediately with zero new labels.
2. **Pretrained Semantic Embeddings (Zero-Shot Transfer)**: Combine TF-IDF + LSA with frozen pretrained sentence-transformer embeddings (e.g., `all-MiniLM-L6-v2` or `bge-small-en`) so conceptual equivalents align without dictionary expansion.
3. **Role-Conditional Skill Weighting & Interaction Features**: Weight role-specific skills higher than generic cross-functional skills (`communication`, `sql`, `data analysis`) and add explicit penalty/interaction features between mandatory coverage and domain similarity to reduce `0 -> 1` false positives (`9` of our `26` errors).
4. **Ensemble Low-Variance & Tree Models with Regularization**: Blend the well-generalized `Support Vector Machine` (`0.9096` test Macro-F1, `-0.0075` gap) with `Logistic Regression` (`0.8714` test Macro-F1, `+0.0145` gap) and regularized `HistGradientBoosting` (`l2_regularization`, tighter `max_leaf_nodes` to curb its `+0.1304` train–test gap).
5. **Probability Calibration & Review Bands**: Fit `CalibratedClassifierCV` on CV folds and flag low-margin predictions (`decision_margin < 0.15`) for human review rather than forcing discrete flips on borderline cases.

---

## 4. How would your solution handle unseen skills, job roles, and candidate profiles?

1. **Open-Vocabulary Unseen Skill Extraction (`extract_unseen_skill_candidates`)**: Beyond the 70+ canonical skills and synonym mappings, `preprocessing/text_preprocessing.py` dynamically extracts candidate terms from JD requirement headers (`Required Skills:`, `Must have`, `Experience with...`), acronyms, and CamelCase/technical tokens (`Polars`, `DuckDB`, `LangGraph`, `Nextflow`, `Bioconductor`). These are matched against resumes via normalized boundaries, punctuation-stripped matching (`lang-graph` <-> `langgraph`), and high-threshold fuzzy matching (`>= 0.90`), verified by `test_unseen_skills_matching` and `test_unseen_job_role_handling`.
2. **Character N-Gram TF-IDF + Latent Semantic Analysis (LSA)**: Because `PairFeatureExtractor` combines `char_wb` (3–5 gram) TF-IDF cosine similarity with joint `TruncatedSVD` LSA similarity, unfamiliar job titles and domain phrasing still produce meaningful similarity signals without requiring hardcoding or retraining.
3. **Explicit Missingness Indicators & Non-Punitive Interpretation**: Missing experience or missing education is encoded as `NaN` (imputed inside the pipeline) paired with binary flags (`resume_exp_missing`, `resume_edu_missing`), rather than `0`. `predict()` explicitly reports `information_limitations` so undetected skills or sparse resumes are flagged as *unverified* instead of confirmed mismatches.
4. **Resilient PDF Ingestion**: `extract_text_from_pdf()` uses PyMuPDF (`pypdf` fallback when native DLL policies restrict `_mupdf`), and gracefully handles corrupt, empty, or scanned image-only PDFs with actionable user warnings.

---

## 5. How would you monitor model performance and detect degradation after deployment?

1. **Input & Feature Drift Monitoring**: Track Population Stability Index (PSI) or Kolmogorov–Smirnov tests on key engineered features (`word_tfidf_cosine`, `mandatory_coverage`, `resume_word_count_log`, `resume_exp_missing` rate, and the share of JD skills falling outside `SKILL_SYNONYMS`). A rise in unseen-skill rate or `resume_is_sparse` rate signals emerging tooling shifts or PDF extraction degradation.
2. **Prediction Distribution & Confidence Drift**: Monitor the rolling share of predicted classes (`0 / 1 / 2`), average `matching_score`, and the proportion of low-margin borderline predictions (`decision_margin < 0.15`). Sudden shifts indicate domain or threshold drift even before ground-truth labels arrive.
3. **Delayed Ground-Truth Feedback Loops**: Log recruiter actions (shortlisted, interviewed, rejected, manual overrides) and periodically recompute **Macro-F1**, per-role precision/recall, and **calibration error (ECE)** across job categories—auditing weaker slices like `Product & Design` (`0.7196` Macro-F1).
4. **Fairness & Slice Auditing**: Continuously monitor false-negative rates across resumes with missing formal degrees, non-traditional career paths, or varying formatting to detect proxy discrimination.
5. **Automated Canary Regression Suite**: Run automated checks (`tests/test_prediction.py` plus golden benchmark pairs) on every pipeline, dictionary, or model update before promoting artifacts.

---

## 6. What are the three most significant limitations of your implementation, and how would you address them?

1. **Synthetic Training Data Does Not Establish Real-World Performance**:
   - *Limitation*: Our `1,492`-row dataset (`1,440` clean pairs) was generated programmatically (`SEED=42`). Real-world resumes exhibit far noisier layouts, multi-column PDF parsing artifacts, subtle phrasing, and true employer-specific hiring rubrics.
   - *Mitigation*: Fine-tune and validate on anonymized, human-labeled historical recruitment outcomes (with recruiter consensus labels) and keep synthetic benchmarks strictly for pipeline verification.
2. **Lexical TF-IDF/LSA + Rule-Based Extraction Cannot Capture Deep Semantic Equivalence**:
   - *Limitation*: While synonym tables and character n-grams handle common variants (`k8s` <-> `kubernetes`, `GA4` <-> `google analytics`), complex conceptual paraphrases (e.g., *"built low-latency inference microservices"* vs *"production ML deployment experience"*) or nuanced seniority in narrative bullets can be missed.
   - *Mitigation*: Integrate pretrained bi-encoder embeddings (e.g., Sentence-BERT / BGE) and/or cross-encoder rerankers, and calibrate probabilities via `CalibratedClassifierCV`.
3. **No OCR for Scanned Image-Only PDFs & English-Only Scope**:
   - *Limitation*: `extract_text_from_pdf()` handles text-selectable PDFs cleanly and warns on scanned PDFs, but does not run OCR on image-only scans, and NLP normalization assumes English text.
   - *Mitigation*: Add an optional OCR fallback (e.g., Tesseract / document layout parsing) for image-based PDFs and multilingual embeddings (`multilingual-e5`) for non-English resumes.
