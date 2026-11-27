# Exploratory Data Analysis (EDA) Report

> **Synthetic Data Disclosure**: This dataset (`dataset/resume_job_dataset.csv`) was synthetically generated with `SEED=42`. Findings verify data integrity and pipeline behavior; synthetic validation does not establish real-world performance.

## 1. Dataset Overview & Hygiene Audit
- **Raw shape**: 1492 rows × 15 columns
- **Exact duplicate rows**: 0 | **Duplicate `(resume_text, job_description)` pairs**: 45
- **Inconsistent records detected**: 8 negative experience values, 7 extreme experience outliers (>45 years), 7 placeholder (`N/A`) resumes
- **Cleaned modeling rows**: 1440 (removed 7 invalid/empty resumes and 45 duplicate pairs)

### Missing Values (Raw Dataset)
| Column | Missing Count | Missing % |
|---|---:|---:|
| `pair_id` | 0 | 0.00% |
| `job_role` | 0 | 0.00% |
| `job_category` | 0 | 0.00% |
| `candidate_profile_type` | 0 | 0.00% |
| `resume_text` | 7 | 0.47% |
| `job_description` | 0 | 0.00% |
| `declared_experience_years` | 91 | 6.10% |
| `required_experience_years` | 0 | 0.00% |
| `declared_education` | 103 | 6.90% |
| `required_education` | 0 | 0.00% |
| `mandatory_skills_count` | 0 | 0.00% |
| `matched_mandatory_count` | 0 | 0.00% |
| `synonym_variant_used` | 0 | 0.00% |
| `record_quality_flag` | 0 | 0.00% |
| `suitability_label` | 0 | 0.00% |

## 2. Class Distribution (Cleaned Dataset)
| Label | Meaning | Count | Share (%) |
|---|---|---:|---:|
| 0 | Unsuitable | 371 | 25.76% |
| 1 | Partially Suitable | 488 | 33.89% |
| 2 | Suitable | 581 | 40.35% |

## 3. Feature Correlations with `suitability_label`
| Feature | Pearson r |
|---|---:|
| `mandatory_coverage` | 0.858 |
| `canonical_skill_recall` | 0.837 |
| `total_matched_skill_count` | 0.825 |
| `canonical_skill_jaccard` | 0.820 |
| `exp_gap` | 0.315 |
| `edu_gap` | 0.285 |
| `edu_field_match` | 0.241 |
| `resume_word_count` | 0.081 |

## 4. Key Analytical Findings
- Finding 1 — Mandatory Skill Coverage Strongly Separates Classes: Mean mandatory skill coverage rises monotonically from 0.148 (Unsuitable) to 0.545 (Partially Suitable) to 0.827 (Suitable), showing the strongest positive correlation with suitability (r = 0.858).
- Finding 2 — Data Hygiene Audit Caught Duplicates, Missing Fields, and Outliers: The raw dataset (1492 rows, 15 columns) contained 45 duplicate (resume, JD) pairs, 91 (6.1%) missing experience entries, 103 (6.9%) missing education entries, 8 negative-experience records, 7 extreme experience outliers (>45 yrs), and 7 placeholder ('N/A') resumes. Deduplication and filtering yielded 1440 clean pairs.
- Finding 3 — Class Distribution Reflects Realistic Screening Funnels: In the cleaned dataset, Suitable (label 2) is the largest class at 581 (40.35%), while Unsuitable (label 0) is 371 (25.76%). Non-uniform class proportions motivate stratified splitting and Macro-F1 rather than accuracy alone.
- Finding 4 — Experience Alone Is Insufficient Without Skill/Domain Alignment: While Suitable candidates average 5.04 years of experience vs 3.36 for Unsuitable candidates, experience gap correlation (r = 0.315) is markedly lower than canonical skill recall (r = 0.837) because senior candidates from mismatched domains remain Unsuitable.
- Finding 5 — Cross-Functional Skills Dominate Demand Alongside Core Technical Tools: Top required skills across all job descriptions include both technical staples (communication, python, git, stakeholder management, sql) and cross-domain soft/analytical skills (communication, sql, data analysis, python), confirming that multi-domain matching cannot rely solely on software engineering keywords.
- Finding 6 — Outlier & Sparsity Inspection Protects Against False Negatives: IQR outlier analysis detected 7 outliers in raw experience years (upper fence 12.0) and 34 word-count outliers in cleaned resumes, validating the need for missingness indicators and bounded feature scaling.

## 5. Generated Visualizations
- `results\figures\01_class_and_category_distribution.png`
- `results\figures\02_missing_and_quality_audit.png`
- `results\figures\03_top_skills_frequency.png`
- `results\figures\04_experience_and_qualification_dist.png`
- `results\figures\05_skills_vs_suitability.png`
- `results\figures\06_correlation_heatmap.png`
