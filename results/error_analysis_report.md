# Error Analysis & Challenging Cases Report

- **Total held-out test samples**: 288
- **Total misclassifications**: 26 (9.03%)
- **Cases analyzed below**: 6

## Case 1: PAIR_1317 — Product Manager (Incorrect Prediction)
- **Profile Type**: `adjacent_partial`
- **Actual Label**: Unsuitable (0)
- **Predicted Label**: Partially Suitable (1)
- **Predicted Probabilities**: {'Unsuitable (0)': 0.032, 'Partially Suitable (1)': 0.9569, 'Suitable (2)': 0.0111}
- **Matched Skills**: communication, data analysis, jira, product management
- **Missing Mandatory Requirements**: agile, scrum, sql, stakeholder management

**Resume Input:**
```text
Career Objective: Seeking a challenging Backend Software Engineer opportunity. Experience: 3.5 years of professional experience as Backend Software Engineer. Education: B.A. in Marketing & Communications. Proficient in Docker, Jira, AWS, Communication, Product Management, Data Analysis. Collaborated with stakeholders to improve quality, efficiency, and measurable KPIs.
```

**Job Description:**
```text
Job Title: Product Manager
Department: Product & Design

We are hiring a Product Manager to join our Product & Design team.
Mandatory Requirements:
- Minimum 3 years of relevant industry experience.
- Must have strong proficiency in: Product Management, Agile, Stakeholder Management, Communication, Amplitude.
- Master's degree or MBA in Business Administration, Computer Science required.

Core Responsibilities & Stack:
- Hands-on experience with Jira, Data Analysis, SQL, Scrum.

Preferred Qualifications:
- Nice to have: Problem Solving, Presentation, Google Analytics.
```

- **Root Cause**: Overlapping cross-functional/adjacent skills (communication, data analysis, jira, product management) and lexical similarity caused the model to over-predict (1 vs actual 0), under-penalizing missing mandatory requirements (agile, scrum, sql).
- **Proposed Improvement**: Add role-conditional skill weighting and explicit interaction/penalty features between domain alignment and mandatory requirement coverage.

## Case 2: PAIR_0841 — Data Scientist (Incorrect Prediction)
- **Profile Type**: `missing_info_match`
- **Actual Label**: Partially Suitable (1)
- **Predicted Label**: Suitable (2)
- **Predicted Probabilities**: {'Unsuitable (0)': 0.0046, 'Partially Suitable (1)': 0.039, 'Suitable (2)': 0.9563}
- **Matched Skills**: machine learning, nlp, python, statistics
- **Missing Mandatory Requirements**: data visualization, pandas, scikit-learn, sql

**Resume Input:**
```text
Role Focus: Data Scientist
Skills: Data Analysis, Python, Machine Learning, NLP, Statistics
Experience: 4.5 years of professional experience as Data Scientist.
```

**Job Description:**
```text
Job Title: Data Scientist
Department: Data & AI

We are hiring a Data Scientist to join our Data & AI team.
Mandatory Requirements:
- Minimum 2 years of relevant industry experience.
- Must have strong proficiency in: Python, MySQL, Machine Learning, Statistics, Optuna.
- Bachelor's degree in Computer Science, Data Science or related field required.

Core Responsibilities & Stack:
- Hands-on experience with Scikit-Learn, Data Visualization, NLP, Pandas.

Preferred Qualifications:
- Nice to have: Communication, AWS, Stakeholder Management.
```

- **Root Cause**: Missing explicit resume metadata (experience years or degree omitted) caused median imputation to smooth over qualification/experience uncertainty, shifting boundary probabilities between adjacent classes (predicted 2 vs actual 1).
- **Proposed Improvement**: Add section-aware confidence calibration and infer seniority cues from project scope when explicit years or degrees are absent.

## Case 3: PAIR_0897 — Product Manager (Incorrect Prediction)
- **Profile Type**: `adjacent_partial`
- **Actual Label**: Unsuitable (0)
- **Predicted Label**: Partially Suitable (1)
- **Predicted Probabilities**: {'Unsuitable (0)': 0.0453, 'Partially Suitable (1)': 0.9509, 'Suitable (2)': 0.0037}
- **Matched Skills**: data analysis, leadership, sql, stakeholder management
- **Missing Mandatory Requirements**: agile, communication, product management, scrum

**Resume Input:**
```text
PROFESSIONAL SUMMARY
Detail-oriented Data Scientist with a track record of delivering high-impact projects.
Experience: 3 years of professional experience as Data Scientist.
CORE COMPETENCIES
Technical & Domain Skills: Leadership, Client Management, Data Analysis, Pandas, MySQL.
WORK HISTORY
- Led end-to-end initiatives utilizing Leadership and Client Management.
Education: B.Tech in Computer Science.
```

**Job Description:**
```text
Job Title: Product Manager
Department: Product & Design

We are hiring a Product Manager to join our Product & Design team.
Mandatory Requirements:
- Minimum 3 years of relevant industry experience.
- Must have strong proficiency in: Product Management, Agile, Stakeholder Management, Communication.
- Master's degree or MBA in Business Administration, Computer Science required.

Core Responsibilities & Stack:
- Hands-on experience with SQL, Data Analysis, Leadership, Scrum.

Preferred Qualifications:
- Nice to have: Problem Solving, Presentation, Google Analytics.
```

- **Root Cause**: Overlapping cross-functional/adjacent skills (data analysis, leadership, sql, stakeholder management) and lexical similarity caused the model to over-predict (1 vs actual 0), under-penalizing missing mandatory requirements (agile, communication, product management).
- **Proposed Improvement**: Add role-conditional skill weighting and explicit interaction/penalty features between domain alignment and mandatory requirement coverage.

## Case 4: PAIR_0141 — Data Scientist (Incorrect Prediction)
- **Profile Type**: `missing_info_match`
- **Actual Label**: Partially Suitable (1)
- **Predicted Label**: Suitable (2)
- **Predicted Probabilities**: {'Unsuitable (0)': 0.013, 'Partially Suitable (1)': 0.0626, 'Suitable (2)': 0.9243}
- **Matched Skills**: numpy, python, sql, statistics
- **Missing Mandatory Requirements**: data analysis, data visualization, machine learning, scikit-learn

**Resume Input:**
```text
Role Focus: Data Scientist
Skills: Python, Statistics, Numpy, SQL, NLP
Education: M.Tech in Data Science.
```

**Job Description:**
```text
Job Title: Data Scientist
Department: Data & AI

We are hiring a Data Scientist to join our Data & AI team.
Mandatory Requirements:
- Minimum 1 years of relevant industry experience.
- Must have strong proficiency in: Python, SQL, Machine Learning, Statistics, MLflow.
- Bachelor's degree in Computer Science, Data Science or related field required.

Core Responsibilities & Stack:
- Hands-on experience with Numpy, Business Intelligence, Data Visualization, Scikit-Learn.

Preferred Qualifications:
- Nice to have: Stakeholder Management, AWS, Spark.
```

- **Root Cause**: Missing explicit resume metadata (experience years or degree omitted) caused median imputation to smooth over qualification/experience uncertainty, shifting boundary probabilities between adjacent classes (predicted 2 vs actual 1).
- **Proposed Improvement**: Add section-aware confidence calibration and infer seniority cues from project scope when explicit years or degrees are absent.

## Case 5: PAIR_0293 — Backend Software Engineer (Incorrect Prediction)
- **Profile Type**: `missing_info_match`
- **Actual Label**: Partially Suitable (1)
- **Predicted Label**: Suitable (2)
- **Predicted Probabilities**: {'Unsuitable (0)': 0.0134, 'Partially Suitable (1)': 0.0713, 'Suitable (2)': 0.9152}
- **Matched Skills**: fastapi, python, rest api, sql
- **Missing Mandatory Requirements**: ci/cd, git

**Resume Input:**
```text
PROFESSIONAL SUMMARY
Detail-oriented Backend Software Engineer with a track record of delivering high-impact projects.

CORE COMPETENCIES
Technical & Domain Skills: Rest Api, Linux, Fastapi, Docker, SQL, Python.
WORK HISTORY
- Led end-to-end initiatives utilizing Rest Api and Linux.
```

**Job Description:**
```text
Position: Backend Software Engineer (Software Engineering)
Experience Needed: 5-7 years
Education: Bachelor's degree in Computer Science, Information Technology or related field
Required Skills: Python, MySQL, Rest Api, GIT, Fastapi, Ci/Cd.
Bonus / Preferred: Communication, Kubernetes, Java.
The ideal candidate will collaborate across teams to deliver measurable business impact.
```

- **Root Cause**: Missing explicit resume metadata (experience years or degree omitted) caused median imputation to smooth over qualification/experience uncertainty, shifting boundary probabilities between adjacent classes (predicted 2 vs actual 1).
- **Proposed Improvement**: Add section-aware confidence calibration and infer seniority cues from project scope when explicit years or degrees are absent.

## Case 6: PAIR_0065 — Cloud & DevOps Engineer (Incorrect Prediction)
- **Profile Type**: `junior_gap`
- **Actual Label**: Suitable (2)
- **Predicted Label**: Partially Suitable (1)
- **Predicted Probabilities**: {'Unsuitable (0)': 0.0037, 'Partially Suitable (1)': 0.9097, 'Suitable (2)': 0.0866}
- **Matched Skills**: aws, devops, docker, git, linux, terraform
- **Missing Mandatory Requirements**: ci/cd, kubernetes, network security

**Resume Input:**
```text
Candidate Profile: Cloud & DevOps Engineer
Experience: 3.5 years of professional experience as Cloud & DevOps Engineer.
Education: B.Tech in Computer Science.
Key Skills & Tools: AWS, GIT, Terraform, Python, Docker, Linux
Highlights:
- Applied AWS in production projects.
- Applied GIT in production projects.
- Applied Terraform in production projects.
- Applied Python in production projects.
- Applied Docker in production projects.
```

**Job Description:**
```text
Job Title: Cloud & DevOps Engineer
Department: Cloud & Security

We are hiring a Cloud & DevOps Engineer to join our Cloud & Security team.
Mandatory Requirements:
- Minimum 5 years of relevant industry experience.
- Must have strong proficiency in: AWS, Docker, Kubernetes, Linux.
- Bachelor's degree in Computer Science, Information Technology or related field required.

Core Responsibilities & Stack:
- Hands-on experience with CI/CD, GIT, Terraform, Network Security.

Preferred Qualifications:
- Nice to have: Communication, Microsoft Azure, Project Management.
```

- **Root Cause**: Borderline candidate sitting near the suitability tier threshold (experience gap or partial mandatory skill coverage amidst otherwise relevant background, compounded by rater boundary ambiguity).
- **Proposed Improvement**: Use ordinal classification or probability-calibrated margin thresholds and flag borderline predictions for human review rather than hard discrete flips.
