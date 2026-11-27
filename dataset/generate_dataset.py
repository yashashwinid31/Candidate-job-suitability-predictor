"""Reproducible synthetic resume-job matching dataset generator.

Generates realistic candidate-job pairs across technical and non-technical domains
with synonym variations, varied resume formats, unseen tools, controlled data
hygiene issues (missing values, duplicates, inconsistent entries) for EDA, and
transparent 3-class ground-truth labeling (0: Unsuitable, 1: Partially Suitable,
2: Suitable).

IMPORTANT DISCLOSURE:
This dataset is synthetically generated using a fixed random seed (SEED=42).
Synthetic validation verifies pipeline behavior and relative model comparisons,
but does NOT establish real-world hiring performance.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42

ROLE_SPECS: dict[str, dict[str, Any]] = {
    "Data Scientist": {
        "category": "Data & AI",
        "mandatory": ["python", "sql", "machine learning", "statistics"],
        "core": ["pandas", "numpy", "scikit-learn", "data visualization", "data analysis", "nlp"],
        "preferred": ["pytorch", "tensorflow", "spark", "aws", "communication", "stakeholder management"],
        "unseen_pool": ["Polars", "DuckDB", "MLflow", "Optuna"],
        "edu_req": "Bachelor's",
        "edu_level": 2,
        "fields": ["Computer Science", "Data Science", "Statistics", "Mathematics"],
        "exp_range": (1, 6),
    },
    "Machine Learning Engineer": {
        "category": "Data & AI",
        "mandatory": ["python", "machine learning", "docker", "git"],
        "core": ["pytorch", "tensorflow", "scikit-learn", "fastapi", "rest api", "ci/cd", "aws"],
        "preferred": ["kubernetes", "linux", "airflow", "nlp", "problem solving", "teamwork"],
        "unseen_pool": ["LangGraph", "vLLM", "Triton", "BentoML"],
        "edu_req": "Bachelor's",
        "edu_level": 2,
        "fields": ["Computer Science", "Artificial Intelligence", "Software Engineering"],
        "exp_range": (2, 7),
    },
    "Backend Software Engineer": {
        "category": "Software Engineering",
        "mandatory": ["python", "sql", "rest api", "git"],
        "core": ["fastapi", "django", "docker", "linux", "ci/cd", "aws"],
        "preferred": ["kubernetes", "graphql", "java", "go", "problem solving", "communication"],
        "unseen_pool": ["Redis", "Kafka", "gRPC", "Celery"],
        "edu_req": "Bachelor's",
        "edu_level": 2,
        "fields": ["Computer Science", "Information Technology", "Software Engineering"],
        "exp_range": (1, 6),
    },
    "Frontend Developer": {
        "category": "Software Engineering",
        "mandatory": ["javascript", "react", "html", "css"],
        "core": ["typescript", "git", "rest api", "ui/ux design", "node.js"],
        "preferred": ["vue", "angular", "figma", "agile", "communication", "teamwork"],
        "unseen_pool": ["Next.js", "Vite", "Playwright", "Storybook"],
        "edu_req": "Bachelor's",
        "edu_level": 2,
        "fields": ["Computer Science", "Information Technology", "Design"],
        "exp_range": (1, 5),
    },
    "Cloud & DevOps Engineer": {
        "category": "Cloud & Security",
        "mandatory": ["aws", "docker", "kubernetes", "linux"],
        "core": ["terraform", "ci/cd", "git", "python", "network security"],
        "preferred": ["azure", "gcp", "problem solving", "project management", "communication"],
        "unseen_pool": ["ArgoCD", "Prometheus", "Grafana", "Helm"],
        "edu_req": "Bachelor's",
        "edu_level": 2,
        "fields": ["Computer Science", "Information Technology", "Computer Engineering"],
        "exp_range": (2, 7),
    },
    "Cybersecurity Analyst": {
        "category": "Cloud & Security",
        "mandatory": ["cybersecurity", "network security", "siem", "linux"],
        "core": ["penetration testing", "python", "git", "problem solving"],
        "preferred": ["aws", "azure", "communication", "stakeholder management", "critical thinking"],
        "unseen_pool": ["CrowdStrike", "Nessus", "MITRE ATT&CK", "Wireshark"],
        "edu_req": "Bachelor's",
        "edu_level": 2,
        "fields": ["Cybersecurity", "Computer Science", "Information Technology"],
        "exp_range": (1, 5),
    },
    "Product Manager": {
        "category": "Product & Design",
        "mandatory": ["product management", "agile", "stakeholder management", "communication"],
        "core": ["scrum", "jira", "user research", "data analysis", "sql", "leadership"],
        "preferred": ["figma", "google analytics", "presentation", "problem solving"],
        "unseen_pool": ["Amplitude", "Mixpanel", "Linear", "Productboard"],
        "edu_req": "Bachelor's",
        "edu_level": 2,
        "fields": ["Business Administration", "Computer Science", "Economics", "Engineering"],
        "exp_range": (2, 7),
    },
    "Financial Analyst": {
        "category": "Finance & Operations",
        "mandatory": ["financial modeling", "excel", "accounting", "budgeting"],
        "core": ["gaap", "sql", "data analysis", "power bi", "communication"],
        "preferred": ["tableau", "python", "presentation", "stakeholder management"],
        "unseen_pool": ["Bloomberg Terminal", "NetSuite", "Anaplan", "QuickBooks"],
        "edu_req": "Bachelor's",
        "edu_level": 2,
        "fields": ["Finance", "Accounting", "Economics", "Business Administration"],
        "exp_range": (1, 6),
    },
    "Digital Marketing Specialist": {
        "category": "Marketing & Growth",
        "mandatory": ["digital marketing", "seo", "google analytics", "content strategy"],
        "core": ["salesforce", "excel", "data analysis", "communication", "presentation"],
        "preferred": ["figma", "project management", "teamwork"],
        "unseen_pool": ["SEMrush", "Ahrefs", "Meta Ads Manager", "Klaviyo"],
        "edu_req": "Bachelor's",
        "edu_level": 2,
        "fields": ["Marketing", "Communications", "Business Administration"],
        "exp_range": (1, 5),
    },
    "HR Talent Acquisition Specialist": {
        "category": "People & Operations",
        "mandatory": ["recruitment", "hris", "communication", "stakeholder management"],
        "core": ["excel", "onboarding", "interviewing", "teamwork", "time management"],
        "preferred": ["data analysis", "power bi", "mentoring", "leadership"],
        "unseen_pool": ["Greenhouse", "Lever", "LinkedIn Recruiter", "Workday Recruiting"],
        "edu_req": "Bachelor's",
        "edu_level": 2,
        "fields": ["Human Resources", "Psychology", "Business Administration"],
        "exp_range": (1, 5),
    },
}

SYNONYM_VARIANTS: dict[str, list[str]] = {
    "python": ["Python", "Python 3", "py"],
    "sql": ["SQL", "PostgreSQL", "MySQL"],
    "machine learning": ["Machine Learning", "ML", "predictive modeling"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "pytorch": ["PyTorch", "Torch"],
    "tensorflow": ["TensorFlow", "Keras"],
    "kubernetes": ["Kubernetes", "k8s"],
    "docker": ["Docker", "containerization"],
    "aws": ["AWS", "Amazon Web Services"],
    "gcp": ["GCP", "Google Cloud Platform"],
    "azure": ["Microsoft Azure", "Azure"],
    "ci/cd": ["CI/CD", "GitHub Actions", "Jenkins"],
    "react": ["React", "React.js", "ReactJS"],
    "node.js": ["Node.js", "NodeJS"],
    "javascript": ["JavaScript", "JS", "ES6"],
    "typescript": ["TypeScript", "TS"],
    "google analytics": ["Google Analytics", "GA4"],
    "excel": ["Excel", "Microsoft Excel", "Pivot Tables"],
    "power bi": ["Power BI", "PowerBI"],
    "nlp": ["NLP", "Natural Language Processing"],
    "ui/ux design": ["UI/UX", "UX Design", "Design Systems"],
    "data analysis": ["Data Analysis", "EDA", "Business Intelligence"],
    "rest api": ["REST APIs", "Microservices", "API Development"],
    "financial modeling": ["Financial Modeling", "DCF Valuation"],
    "budgeting": ["Budgeting & Forecasting", "FP&A"],
    "recruitment": ["Talent Acquisition", "Full-Cycle Recruitment"],
    "hris": ["HRIS", "Workday"],
    "communication": ["Written & Verbal Communication", "Communication"],
    "stakeholder management": ["Stakeholder Management", "Client Management"],
}

DEGREES = [
    ("Diploma in Applied Studies", 1),
    ("Associate Degree in Information Systems", 1),
    ("B.Tech in Computer Science", 2),
    ("B.Sc in Statistics", 2),
    ("BBA in Business Administration", 2),
    ("B.Com in Finance & Accounting", 2),
    ("B.A. in Marketing & Communications", 2),
    ("M.Tech in Data Science", 3),
    ("M.Sc in Machine Learning", 3),
    ("MBA in Strategy & Finance", 3),
    ("PhD in Computer Science", 4),
]


def _render_skill(skill: str, rng: np.random.Generator, use_synonym: bool) -> str:
    if use_synonym and skill in SYNONYM_VARIANTS:
        return str(rng.choice(SYNONYM_VARIANTS[skill]))
    return skill.title() if len(skill) > 3 else skill.upper()


def _build_job_description(
    role_name: str,
    spec: dict[str, Any],
    rng: np.random.Generator,
    req_exp: int,
    req_edu_level: int,
    unseen_req: str | None,
) -> tuple[str, list[str]]:
    mandatory_list = list(spec["mandatory"])
    core_sample = list(rng.choice(spec["core"], size=min(4, len(spec["core"])), replace=False))
    pref_sample = list(rng.choice(spec["preferred"], size=min(3, len(spec["preferred"])), replace=False))

    mandatory_display = [_render_skill(s, rng, rng.random() < 0.35) for s in mandatory_list]
    if unseen_req:
        mandatory_display.append(unseen_req)

    core_display = [_render_skill(s, rng, rng.random() < 0.35) for s in core_sample]
    pref_display = [_render_skill(s, rng, rng.random() < 0.3) for s in pref_sample]

    edu_text = {
        1: "Diploma or Associate degree",
        2: f"Bachelor's degree in {', '.join(spec['fields'][:2])} or related field",
        3: f"Master's degree or MBA in {', '.join(spec['fields'][:2])}",
    }.get(req_edu_level, "Bachelor's degree")

    jd_templates = [
        (
            f"Job Title: {role_name}\n"
            f"Department: {spec['category']}\n\n"
            f"We are hiring a {role_name} to join our {spec['category']} team.\n"
            f"Mandatory Requirements:\n"
            f"- Minimum {req_exp} years of relevant industry experience.\n"
            f"- Must have strong proficiency in: {', '.join(mandatory_display)}.\n"
            f"- {edu_text} required.\n\n"
            f"Core Responsibilities & Stack:\n"
            f"- Hands-on experience with {', '.join(core_display)}.\n\n"
            f"Preferred Qualifications:\n"
            f"- Nice to have: {', '.join(pref_display)}."
        ),
        (
            f"Position: {role_name} ({spec['category']})\n"
            f"Experience Needed: {req_exp}-{req_exp + 2} years\n"
            f"Education: {edu_text}\n"
            f"Required Skills: {', '.join(mandatory_display)}, {', '.join(core_display[:2])}.\n"
            f"Bonus / Preferred: {', '.join(pref_display)}.\n"
            f"The ideal candidate will collaborate across teams to deliver measurable business impact."
        ),
    ]
    jd_text = str(rng.choice(jd_templates))
    return jd_text, mandatory_list + ([unseen_req.lower()] if unseen_req else [])


def _build_resume(
    skills: list[str],
    unseen_skills: list[str],
    exp_years: float,
    degree_text: str,
    role_focus: str,
    rng: np.random.Generator,
    omit_exp: bool = False,
    omit_edu: bool = False,
    sparse_format: bool = False,
    use_synonyms: bool = True,
) -> str:
    rendered_skills = [_render_skill(s, rng, use_synonyms and rng.random() < 0.65) for s in skills]
    rendered_skills.extend(unseen_skills)
    rng.shuffle(rendered_skills)

    exp_line = "" if omit_exp else f"Experience: {exp_years:g} years of professional experience as {role_focus}."
    edu_line = "" if omit_edu else f"Education: {degree_text}."

    if sparse_format:
        parts = [f"Role Focus: {role_focus}", f"Skills: {', '.join(rendered_skills[:5])}"]
        if exp_line:
            parts.append(exp_line)
        if edu_line:
            parts.append(edu_line)
        return "\n".join(parts)

    fmt = int(rng.integers(0, 3))
    if fmt == 0:
        return (
            f"PROFESSIONAL SUMMARY\n"
            f"Detail-oriented {role_focus} with a track record of delivering high-impact projects.\n"
            f"{exp_line}\n"
            f"CORE COMPETENCIES\n"
            f"Technical & Domain Skills: {', '.join(rendered_skills)}.\n"
            f"WORK HISTORY\n"
            f"- Led end-to-end initiatives utilizing {rendered_skills[0] if rendered_skills else role_focus} "
            f"and {rendered_skills[1] if len(rendered_skills) > 1 else 'cross-functional planning'}.\n"
            f"{edu_line}"
        ).strip()
    if fmt == 1:
        bullets = "\n".join([f"- Applied {sk} in production projects." for sk in rendered_skills[:5]])
        return (
            f"Candidate Profile: {role_focus}\n"
            f"{exp_line}\n"
            f"{edu_line}\n"
            f"Key Skills & Tools: {', '.join(rendered_skills)}\n"
            f"Highlights:\n{bullets}"
        ).strip()
    return (
        f"Career Objective: Seeking a challenging {role_focus} opportunity. "
        f"{exp_line} {edu_line} "
        f"Proficient in {', '.join(rendered_skills)}. "
        f"Collaborated with stakeholders to improve quality, efficiency, and measurable KPIs."
    ).strip()


def generate_dataset(output_path: str | Path = "dataset/resume_job_dataset.csv", n_base: int = 1440) -> pd.DataFrame:
    """Generate the reproducible dataset with realistic noise and EDA quality cases."""
    rng = np.random.default_rng(SEED)
    roles = list(ROLE_SPECS.keys())
    rows: list[dict[str, Any]] = []

    profile_types = [
        "strong_match",        # 0: High skill, exp, edu alignment
        "synonym_match",       # 1: Same skills expressed via synonyms/aliases
        "adjacent_partial",    # 2: Adjacent role / partial mandatory skills
        "junior_gap",          # 3: Good skills, slightly/moderately short on experience
        "missing_info_match",  # 4: Strong skills but missing exp or edu explicitly
        "domain_mismatch",     # 5: Wrong domain entirely
        "over_title_mismatch", # 6: Generic soft skills only / low technical overlap
    ]
    profile_probs = [0.16, 0.12, 0.28, 0.14, 0.08, 0.14, 0.08]

    for i in range(n_base):
        target_role = roles[i % len(roles)]
        spec = ROLE_SPECS[target_role]
        profile = str(rng.choice(profile_types, p=profile_probs))

        req_exp = int(rng.integers(spec["exp_range"][0], spec["exp_range"][1] + 1))
        req_edu_level = int(rng.choice([2, 2, 2, 3]))
        use_unseen = rng.random() < 0.30
        unseen_req = str(rng.choice(spec["unseen_pool"])) if use_unseen else None

        jd_text, mandatory_full = _build_job_description(
            target_role, spec, rng, req_exp, req_edu_level, unseen_req
        )

        # Sample candidate attributes according to profile type
        omit_exp = False
        omit_edu = False
        sparse_format = False
        use_synonyms = profile in {"synonym_match", "strong_match", "adjacent_partial"}

        if profile in {"strong_match", "synonym_match"}:
            cand_role = target_role
            # Match all or almost all mandatory skills
            keep_mand = spec["mandatory"] if rng.random() < 0.85 else spec["mandatory"][:-1]
            core_k = int(rng.integers(3, min(6, len(spec["core"])) + 1))
            pref_k = int(rng.integers(1, min(4, len(spec["preferred"])) + 1))
            cand_skills = (
                list(keep_mand)
                + list(rng.choice(spec["core"], size=core_k, replace=False))
                + list(rng.choice(spec["preferred"], size=pref_k, replace=False))
            )
            cand_unseen = [unseen_req] if (unseen_req and rng.random() < 0.80) else []
            cand_exp = float(np.clip(req_exp + rng.uniform(0.0, 4.0), 0.5, 15.0))
            cand_exp = round(cand_exp * 2) / 2
            eligible_degrees = [d for d in DEGREES if d[1] >= req_edu_level]
            deg_text, cand_edu_lvl = eligible_degrees[int(rng.integers(0, len(eligible_degrees)))]

        elif profile == "adjacent_partial":
            # Pick another role (sometimes same category, sometimes neighboring)
            other_roles = [r for r in roles if r != target_role]
            cand_role = str(rng.choice(other_roles))
            adj_spec = ROLE_SPECS[cand_role]
            mand_keep_n = int(rng.integers(1, max(2, len(spec["mandatory"]))))
            cand_skills = (
                list(rng.choice(spec["mandatory"], size=mand_keep_n, replace=False))
                + list(rng.choice(spec["core"], size=2, replace=False))
                + list(rng.choice(adj_spec["core"], size=2, replace=False))
            )
            cand_unseen = [unseen_req] if (unseen_req and rng.random() < 0.35) else []
            cand_exp = round(float(np.clip(req_exp + rng.uniform(-1.5, 2.0), 0.5, 12.0)) * 2) / 2
            deg_text, cand_edu_lvl = DEGREES[int(rng.integers(2, len(DEGREES)))]

        elif profile == "junior_gap":
            cand_role = target_role
            keep_n = int(rng.integers(2, len(spec["mandatory"]) + 1))
            cand_skills = (
                list(rng.choice(spec["mandatory"], size=keep_n, replace=False))
                + list(rng.choice(spec["core"], size=3, replace=False))
            )
            cand_unseen = [unseen_req] if (unseen_req and rng.random() < 0.4) else []
            cand_exp = round(float(max(0.0, req_exp - rng.uniform(1.0, 3.0))) * 2) / 2
            deg_text, cand_edu_lvl = DEGREES[int(rng.integers(0, len(DEGREES) - 1))]

        elif profile == "missing_info_match":
            cand_role = target_role
            keep_n = int(rng.integers(3, len(spec["mandatory"]) + 1))
            cand_skills = (
                list(rng.choice(spec["mandatory"], size=keep_n, replace=False))
                + list(rng.choice(spec["core"], size=3, replace=False))
            )
            cand_unseen = [unseen_req] if (unseen_req and rng.random() < 0.5) else []
            cand_exp = round(float(np.clip(req_exp + rng.uniform(-0.5, 3.0), 0.5, 12.0)) * 2) / 2
            deg_text, cand_edu_lvl = DEGREES[int(rng.integers(2, len(DEGREES)))]
            omit_exp = rng.random() < 0.65
            omit_edu = rng.random() < 0.65
            sparse_format = rng.random() < 0.45

        elif profile == "domain_mismatch":
            # Pick a role from a different category
            diff_roles = [r for r in roles if ROLE_SPECS[r]["category"] != spec["category"]]
            cand_role = str(rng.choice(diff_roles))
            other_spec = ROLE_SPECS[cand_role]
            cand_skills = list(other_spec["mandatory"]) + list(
                rng.choice(other_spec["core"], size=3, replace=False)
            )
            cand_unseen = []
            cand_exp = round(float(rng.uniform(0.5, 8.0)) * 2) / 2
            deg_text, cand_edu_lvl = DEGREES[int(rng.integers(0, len(DEGREES)))]

        else:  # over_title_mismatch
            cand_role = "Operations & General Support"
            cand_skills = ["communication", "teamwork", "time management", "excel"]
            cand_unseen = []
            cand_exp = round(float(rng.uniform(0.0, 3.0)) * 2) / 2
            deg_text, cand_edu_lvl = DEGREES[int(rng.integers(0, 4))]
            sparse_format = rng.random() < 0.35

        cand_skills = list(dict.fromkeys(cand_skills))
        resume_text = _build_resume(
            skills=cand_skills,
            unseen_skills=cand_unseen,
            exp_years=cand_exp,
            degree_text=deg_text,
            role_focus=cand_role,
            rng=rng,
            omit_exp=omit_exp,
            omit_edu=omit_edu,
            sparse_format=sparse_format,
            use_synonyms=use_synonyms,
        )

        # Ground-truth scoring methodology (combining mandatory, core, exp, edu, domain)
        cand_lower = set(cand_skills + [u.lower() for u in cand_unseen])
        mand_matched = sum(1 for m in mandatory_full if m in cand_lower)
        mand_ratio = mand_matched / max(1, len(mandatory_full))

        all_jd_skills = set(spec["mandatory"]) | set(spec["core"]) | set(spec["preferred"])
        overall_ratio = len(cand_lower & all_jd_skills) / max(1, len(all_jd_skills))

        exp_score = 1.0 if cand_exp >= req_exp else max(0.0, 1.0 - (req_exp - cand_exp) / max(2.0, req_exp))
        edu_score = 1.0 if cand_edu_lvl >= req_edu_level else 0.5
        domain_score = 1.0 if cand_role == target_role else (
            0.55 if ROLE_SPECS.get(cand_role, {}).get("category") == spec["category"] else 0.1
        )

        composite = (
            0.40 * mand_ratio
            + 0.25 * overall_ratio
            + 0.15 * exp_score
            + 0.10 * edu_score
            + 0.10 * domain_score
        )
        # Penalize if fewer than half of mandatory requirements are satisfied
        if mand_ratio < 0.45:
            composite = min(composite, 0.43)

        if composite >= 0.70 and mand_ratio >= 0.75:
            label = 2  # Suitable
        elif composite >= 0.42 and mand_ratio >= 0.25:
            label = 1  # Partially Suitable
        else:
            label = 0  # Unsuitable

        # Realistic human-rater boundary noise (~6% on near-threshold samples)
        if (0.64 <= composite <= 0.75 or 0.37 <= composite <= 0.47) and rng.random() < 0.22:
            if label == 2:
                label = 1
            elif label == 0:
                label = 1
            elif rng.random() < 0.5:
                label = 2 if composite >= 0.65 else 0

        rows.append({
            "pair_id": f"PAIR_{i + 1:04d}",
            "job_role": target_role,
            "job_category": spec["category"],
            "candidate_profile_type": profile,
            "resume_text": resume_text,
            "job_description": jd_text,
            "declared_experience_years": np.nan if omit_exp else cand_exp,
            "required_experience_years": float(req_exp),
            "declared_education": np.nan if omit_edu else deg_text,
            "required_education": spec["edu_req"],
            "mandatory_skills_count": len(mandatory_full),
            "matched_mandatory_count": mand_matched,
            "synonym_variant_used": bool(use_synonyms),
            "record_quality_flag": "missing_fields" if (omit_exp or omit_edu) else "clean",
            "suitability_label": int(label),
        })

    df = pd.DataFrame(rows)

    # Inject controlled data-hygiene artifacts for EDA detection & cleaning verification:
    # 1) ~2% exact duplicate rows (30 rows)
    dup_indices = rng.choice(df.index, size=30, replace=False)
    dup_df = df.loc[dup_indices].copy()
    dup_df["record_quality_flag"] = "duplicate_record"

    # 2) ~1.5% inconsistent/noisy records (22 rows): invalid negative exp, placeholder strings, empty resume
    inconsistent_rows: list[dict[str, Any]] = []
    sample_inc = rng.choice(df.index, size=22, replace=False)
    for k, idx in enumerate(sample_inc):
        rec = df.loc[idx].to_dict()
        rec["pair_id"] = f"PAIR_INC_{k + 1:03d}"
        if k < 8:
            rec["declared_experience_years"] = -2.0  # Impossible negative years
            rec["record_quality_flag"] = "inconsistent_negative_exp"
        elif k < 15:
            rec["resume_text"] = "N/A"
            rec["declared_experience_years"] = np.nan
            rec["declared_education"] = np.nan
            rec["suitability_label"] = 0
            rec["record_quality_flag"] = "incomplete_resume_na"
        else:
            rec["declared_experience_years"] = 65.0  # Outlier experience
            rec["record_quality_flag"] = "outlier_experience"
        inconsistent_rows.append(rec)

    full_df = pd.concat([df, dup_df, pd.DataFrame(inconsistent_rows)], ignore_index=True)
    # Shuffle deterministically
    full_df = full_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(out_path, index=False)
    return full_df


if __name__ == "__main__":
    df_out = generate_dataset()
    print(f"Generated dataset with shape {df_out.shape} at dataset/resume_job_dataset.csv")
    print("Label distribution:\n", df_out["suitability_label"].value_counts().sort_index())
    print("Record quality flags:\n", df_out["record_quality_flag"].value_counts())
