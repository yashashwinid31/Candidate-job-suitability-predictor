# Dataset Documentation & Labeling Methodology

## 1. Source, License, and Synthetic Data Disclosure
- **Dataset file**: `dataset/resume_job_dataset.csv`
- **Generation script**: `dataset/generate_dataset.py` (fixed seed `SEED = 42`, NumPy `default_rng(42)` + Pandas)
- **Source & License**: Independently generated synthetic benchmark dataset created specifically for the CampusPe AI/ML Internship Technical Assignment (MIT / open educational use within this repository).
- **Important Disclosure**: **Synthetic validation does not establish real-world hiring performance.** Although the generator models multi-domain roles, synonym variations, missing sections, data-hygiene defects, and human-rater boundary ambiguity, synthetic distributions cannot replace evaluation on real-world, human-annotated recruitment corpora.

## 2. Ground-Truth Labels
| Label | Category | Definition |
|---:|---|---|
| `0` | **Unsuitable** | Major mismatch in mandatory skills or domain, or composite fit < 0.42 / mandatory ratio < 0.25. |
| `1` | **Partially Suitable** | Partial mandatory skill coverage, adjacent domain transferability, or minor/moderate experience or qualification gaps (composite 0.42–0.70 or mandatory ratio 0.25–0.75). |
| `2` | **Suitable** | Strong domain and mandatory skill coverage (`>= 0.75`) plus aligned experience and education (`composite >= 0.70`). |

## 3. Labeling Methodology
Each candidate–job pair is generated across 10 technical and non-technical roles (`Data Scientist`, `Machine Learning Engineer`, `Backend Software Engineer`, `Frontend Developer`, `Cloud & DevOps Engineer`, `Cybersecurity Analyst`, `Product Manager`, `Financial Analyst`, `Digital Marketing Specialist`, `HR Talent Acquisition Specialist`) and 7 candidate profile archetypes (`strong_match`, `synonym_match`, `adjacent_partial`, `junior_gap`, `missing_info_match`, `domain_mismatch`, `over_title_mismatch`).

Ground-truth composite suitability combines:
- **40%** Mandatory skill satisfaction ratio (including unseen/emerging tool requirements in ~30% of JDs)
- **25%** Overall skill overlap (core + preferred + soft skills)
- **15%** Experience alignment
- **10%** Qualification level alignment
- **10%** Domain/role alignment

To reflect real-world evaluator subjectivity rather than trivial rule separability, borderline pairs near decision thresholds (`0.37–0.47` and `0.64–0.75`) receive probabilistic human-rater boundary flips (~22% chance on borderline pairs).

## 4. Data Hygiene, Missing Values, Duplicates, and Inconsistencies
Raw dataset inspection (`1,492` rows × `15` columns) documented in `results/eda_report.md`:
- **Missing values**: `91` (`6.10%`) in `declared_experience_years`, `103` (`6.90%`) in `declared_education`, `7` (`0.47%`) in `resume_text` (from `'N/A'` placeholder entries).
- **Duplicates**: `45` duplicate `(resume_text, job_description)` pairs.
- **Inconsistent records**: `8` negative experience records (`-2.0`), `7` extreme experience outliers (`65.0` years), and `7` placeholder (`N/A`) resumes.
- **Cleaning before modeling**: `clean_dataset_for_modeling()` drops placeholder/empty texts (<5 words) and deduplicates `(resume_text, job_description)` pairs, yielding `1,440` clean modeling pairs (`371` Unsuitable, `488` Partially Suitable, `581` Suitable). Crucially, ML models only receive `resume_text` and `job_description` — metadata columns are never passed as features.

## 5. Assumptions, Limitations, and Potential Biases
1. **English-only text**: Current preprocessing assumes English resumes and job descriptions.
2. **Template diversity limit**: Synthetic formatting spans 3–4 template styles; real resumes contain multi-column PDFs, tables, and unconventional section headers.
3. **Proxy bias risk**: Degree-level and years-of-experience proxies can undervalue self-taught or non-traditional candidates if relied upon heavily without portfolio/project verification.
4. **Domain scope**: 10 representative roles are modeled; unseen domains rely on open-vocabulary requirement extraction and character/word TF-IDF + LSA generalization rather than domain-specific training examples.
