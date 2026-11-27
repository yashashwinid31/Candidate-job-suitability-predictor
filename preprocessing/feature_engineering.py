"""Leakage-free scikit-learn feature engineering pipeline for resume-job matching."""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from preprocessing.text_preprocessing import (
    EDUCATION_LEVEL_NAMES,
    ExtractedProfile,
    fuzzy_skill_in_text,
    normalize_for_tfidf,
    parse_profile,
    tokenize_without_stopwords,
)

STRUCTURED_FEATURE_NAMES: list[str] = [
    "word_tfidf_cosine",
    "char_tfidf_cosine",
    "lsa_cosine_sim",
    "canonical_skill_recall",
    "canonical_skill_jaccard",
    "mandatory_skill_coverage",
    "mandatory_missing_count",
    "mandatory_missing_ratio",
    "soft_skill_coverage",
    "unseen_skill_coverage",
    "total_matched_skill_count",
    "resume_exp_years",
    "jd_exp_years",
    "exp_gap",
    "exp_ratio",
    "resume_exp_missing",
    "jd_exp_missing",
    "resume_edu_level",
    "jd_edu_level",
    "edu_gap",
    "edu_field_match",
    "resume_edu_missing",
    "jd_edu_missing",
    "resume_word_count_log",
    "jd_word_count_log",
    "resume_is_sparse",
]


def _row_cosine_sim(mat_a: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
    """Compute row-wise cosine similarity between two 2D dense or sparse matrices."""
    if hasattr(mat_a, "multiply"):
        num = np.asarray(mat_a.multiply(mat_b).sum(axis=1)).ravel()
        norm_a = np.sqrt(np.asarray(mat_a.multiply(mat_a).sum(axis=1)).ravel())
        norm_b = np.sqrt(np.asarray(mat_b.multiply(mat_b).sum(axis=1)).ravel())
    else:
        num = np.sum(mat_a * mat_b, axis=1)
        norm_a = np.linalg.norm(mat_a, axis=1)
        norm_b = np.linalg.norm(mat_b, axis=1)
    denom = norm_a * norm_b
    return np.where(denom > 1e-12, num / denom, 0.0)


def compute_pair_diagnostics(resume_text: str, jd_text: str) -> dict[str, Any]:
    """Extract structured matching diagnostics between one resume and job description.

    Clearly distinguishes missing information from confirmed mismatches and handles
    unseen skills dynamically without retraining.
    """
    res_prof: ExtractedProfile = parse_profile(resume_text, is_job_description=False)
    jd_prof: ExtractedProfile = parse_profile(jd_text, is_job_description=True)

    res_low = res_prof.cleaned_text.lower()
    res_tok_set = set(res_prof.tokens)

    # 1. Canonical skill matching
    matched_canonical = sorted(res_prof.canonical_skills & jd_prof.canonical_skills)

    # 2. Unseen / open-vocabulary JD skill matching
    jd_unseen_all = jd_prof.unseen_skills | jd_prof.mandatory_unseen_skills
    matched_unseen: list[str] = []
    for sk in sorted(jd_unseen_all):
        if fuzzy_skill_in_text(sk, res_low, res_tok_set):
            matched_unseen.append(sk)

    matched_all = sorted(set(matched_canonical) | set(matched_unseen))

    # 3. Mandatory requirements check
    missing_mandatory_canon = sorted(jd_prof.mandatory_skills - res_prof.canonical_skills)
    missing_mandatory_unseen = [
        sk for sk in sorted(jd_prof.mandatory_unseen_skills) if sk not in matched_unseen
    ]
    missing_mandatory = sorted(set(missing_mandatory_canon) | set(missing_mandatory_unseen))

    total_mandatory = len(jd_prof.mandatory_skills) + len(jd_prof.mandatory_unseen_skills)
    matched_mandatory_count = total_mandatory - len(missing_mandatory)
    mandatory_coverage = (
        matched_mandatory_count / total_mandatory if total_mandatory > 0 else 1.0
    )

    # 4. Canonical & soft skill metrics
    jd_canon_count = len(jd_prof.canonical_skills)
    canonical_recall = len(matched_canonical) / jd_canon_count if jd_canon_count > 0 else 0.0
    union_canon = len(res_prof.canonical_skills | jd_prof.canonical_skills)
    canonical_jaccard = len(matched_canonical) / union_canon if union_canon > 0 else 0.0

    jd_soft_count = len(jd_prof.soft_skills)
    soft_coverage = (
        len(res_prof.soft_skills & jd_prof.soft_skills) / jd_soft_count
        if jd_soft_count > 0
        else 1.0
    )
    unseen_coverage = (
        len(matched_unseen) / len(jd_unseen_all) if len(jd_unseen_all) > 0 else 1.0
    )

    # 5. Experience alignment (missing != 0)
    res_exp = res_prof.experience_years
    jd_exp = jd_prof.experience_years
    res_exp_missing = res_exp is None
    jd_exp_missing = jd_exp is None

    if not res_exp_missing and not jd_exp_missing:
        exp_gap = float(res_exp - jd_exp)
        exp_ratio = float(min(res_exp / max(jd_exp, 0.5), 2.0))
    else:
        exp_gap = 0.0
        exp_ratio = 1.0

    # 6. Education alignment (missing != mismatch)
    res_edu = res_prof.education_level
    jd_edu = jd_prof.education_level
    res_edu_missing = res_edu is None
    jd_edu_missing = jd_edu is None

    if not res_edu_missing and not jd_edu_missing:
        edu_gap = float(res_edu - jd_edu)
    else:
        edu_gap = 0.0

    if res_prof.education_fields and jd_prof.education_fields:
        edu_field_match = float(
            len(res_prof.education_fields & jd_prof.education_fields)
            / len(jd_prof.education_fields)
        )
    else:
        edu_field_match = 0.5  # Neutral when field is unspecified

    # 7. Information limitations (never confuse undetected with absent!)
    limitations: list[str] = []
    if res_prof.is_sparse:
        limitations.append(
            f"Resume text is sparse ({res_prof.word_count} words); undetected skills or credentials may still exist."
        )
    if res_exp_missing:
        limitations.append(
            "Explicit years of work experience were not detected in the resume; experience sufficiency could not be confirmed."
        )
    if jd_exp_missing:
        limitations.append(
            "Job description does not specify a minimum years-of-experience requirement."
        )
    if res_edu_missing:
        limitations.append(
            "No formal educational degree was detected in the resume; qualification alignment is unverified."
        )
    if jd_edu_missing:
        limitations.append(
            "Job description does not specify a formal minimum education requirement."
        )
    if jd_unseen_all:
        unmatched_unseen = [s for s in sorted(jd_unseen_all) if s not in matched_unseen]
        if unmatched_unseen:
            limitations.append(
                f"Job description includes specialized/unseen terms ({', '.join(unmatched_unseen[:5])}); "
                "absence of exact text match does not prove lack of capability."
            )
    if not jd_prof.canonical_skills and not jd_unseen_all:
        limitations.append(
            "Few structured skills were detected in the job description; scoring relies more heavily on contextual text similarity."
        )

    # Human-readable assessments
    if res_exp_missing and jd_exp_missing:
        exp_assessment = "Experience not specified in either the resume or job description."
    elif res_exp_missing:
        exp_assessment = (
            f"Resume does not state explicit years of experience (JD requests ~{jd_exp:g}+ years); unverified."
        )
    elif jd_exp_missing:
        exp_assessment = (
            f"Candidate shows ~{res_exp:g} years of experience; job description states no explicit minimum."
        )
    elif res_exp >= jd_exp:
        exp_assessment = (
            f"Meets or exceeds requirement: candidate has ~{res_exp:g} years vs {jd_exp:g}+ years requested."
        )
    elif res_exp >= jd_exp - 1.0:
        exp_assessment = (
            f"Slightly below target: candidate has ~{res_exp:g} years vs {jd_exp:g}+ years requested."
        )
    else:
        exp_assessment = (
            f"Below requirement: candidate has ~{res_exp:g} years vs {jd_exp:g}+ years requested."
        )

    res_edu_label = EDUCATION_LEVEL_NAMES.get(res_edu or 0, "Not specified")
    jd_edu_label = EDUCATION_LEVEL_NAMES.get(jd_edu or 0, "Not specified")
    if res_edu_missing and jd_edu_missing:
        qual_assessment = "Educational qualifications not specified in either resume or job description."
    elif res_edu_missing:
        qual_assessment = (
            f"Educational qualification not detected in resume (JD mentions {jd_edu_label}); unverified."
        )
    elif jd_edu_missing:
        qual_assessment = (
            f"Candidate holds {res_edu_label}; job description states no formal degree minimum."
        )
    elif res_edu >= jd_edu:
        field_note = " with aligned field of study" if edu_field_match >= 0.5 and res_prof.education_fields else ""
        qual_assessment = f"Meets qualification requirement: {res_edu_label} (required: {jd_edu_label}){field_note}."
    else:
        qual_assessment = f"Below stated qualification level: {res_edu_label} vs {jd_edu_label} requested."

    return {
        "resume_profile": res_prof,
        "jd_profile": jd_prof,
        "matched_skills": matched_all,
        "matched_canonical": matched_canonical,
        "matched_unseen": matched_unseen,
        "missing_mandatory_requirements": missing_mandatory,
        "mandatory_coverage": mandatory_coverage,
        "mandatory_missing_count": len(missing_mandatory),
        "mandatory_missing_ratio": 1.0 - mandatory_coverage if total_mandatory > 0 else 0.0,
        "canonical_skill_recall": canonical_recall,
        "canonical_skill_jaccard": canonical_jaccard,
        "soft_skill_coverage": soft_coverage,
        "unseen_skill_coverage": unseen_coverage,
        "total_matched_skill_count": len(matched_all),
        "resume_exp_years": res_exp,
        "jd_exp_years": jd_exp,
        "exp_gap": exp_gap,
        "exp_ratio": exp_ratio,
        "resume_exp_missing": float(res_exp_missing),
        "jd_exp_missing": float(jd_exp_missing),
        "resume_edu_level": float(res_edu) if res_edu is not None else np.nan,
        "jd_edu_level": float(jd_edu) if jd_edu is not None else np.nan,
        "edu_gap": edu_gap,
        "edu_field_match": edu_field_match,
        "resume_edu_missing": float(res_edu_missing),
        "jd_edu_missing": float(jd_edu_missing),
        "resume_word_count_log": float(np.log1p(res_prof.word_count)),
        "jd_word_count_log": float(np.log1p(jd_prof.word_count)),
        "resume_is_sparse": float(res_prof.is_sparse),
        "experience_assessment": exp_assessment,
        "qualification_assessment": qual_assessment,
        "information_limitations": limitations,
    }


def _extract_dataframe_inputs(X: Any) -> tuple[list[str], list[str]]:
    if isinstance(X, pd.DataFrame):
        resumes = X["resume_text"].fillna("").astype(str).tolist()
        jds = X["job_description"].fillna("").astype(str).tolist()
        return resumes, jds
    resumes = [str(row[0] or "") for row in X]
    jds = [str(row[1] or "") for row in X]
    return resumes, jds


@functools.lru_cache(maxsize=8192)
def _cached_structured_row(res_text: str, jd_text: str) -> tuple[float, ...]:
    """Pure, row-independent structured NLP feature extraction (safe across CV folds)."""
    d = compute_pair_diagnostics(res_text, jd_text)
    return (
        float(d["canonical_skill_recall"]),
        float(d["canonical_skill_jaccard"]),
        float(d["mandatory_coverage"]),
        float(d["mandatory_missing_count"]),
        float(d["mandatory_missing_ratio"]),
        float(d["soft_skill_coverage"]),
        float(d["unseen_skill_coverage"]),
        float(d["total_matched_skill_count"]),
        float(d["resume_exp_years"]) if d["resume_exp_years"] is not None else np.nan,
        float(d["jd_exp_years"]) if d["jd_exp_years"] is not None else np.nan,
        float(d["exp_gap"]),
        float(d["exp_ratio"]),
        float(d["resume_exp_missing"]),
        float(d["jd_exp_missing"]),
        float(d["resume_edu_level"]),
        float(d["jd_edu_level"]),
        float(d["edu_gap"]),
        float(d["edu_field_match"]),
        float(d["resume_edu_missing"]),
        float(d["jd_edu_missing"]),
        float(d["resume_word_count_log"]),
        float(d["jd_word_count_log"]),
        float(d["resume_is_sparse"]),
    )


class PairFeatureExtractor(BaseEstimator, TransformerMixin):
    """Leakage-free feature transformer for (resume_text, job_description) pairs.

    Fits TF-IDF vectorizers, TruncatedSVD latent semantic space, SimpleImputer,
    and StandardScaler strictly on training data inside sklearn Pipelines/CV.
    """

    def __init__(
        self,
        max_word_features: int = 2500,
        max_char_features: int = 2500,
        lsa_components: int = 16,
    ) -> None:
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.lsa_components = lsa_components

    def fit(self, X: Any, y: Any = None) -> "PairFeatureExtractor":
        resumes, jds = _extract_dataframe_inputs(X)
        corpus = resumes + jds

        self.word_vectorizer_ = TfidfVectorizer(
            preprocessor=normalize_for_tfidf,
            tokenizer=tokenize_without_stopwords,
            token_pattern=None,
            ngram_range=(1, 2),
            max_features=self.max_word_features,
            min_df=2,
            sublinear_tf=True,
        )
        word_matrix = self.word_vectorizer_.fit_transform(corpus)

        self.char_vectorizer_ = TfidfVectorizer(
            preprocessor=normalize_for_tfidf,
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=self.max_char_features,
            min_df=2,
            sublinear_tf=True,
        )
        self.char_vectorizer_.fit(corpus)

        n_comp = min(self.lsa_components, max(1, min(word_matrix.shape) - 1))
        self.svd_ = TruncatedSVD(n_components=n_comp, random_state=42)
        self.svd_.fit(word_matrix)

        raw_matrix = self._compute_raw_features(resumes, jds)
        self.imputer_ = SimpleImputer(strategy="median")
        imputed = self.imputer_.fit_transform(raw_matrix)

        self.scaler_ = StandardScaler()
        self.scaler_.fit(imputed)
        return self

    def _compute_raw_features(self, resumes: list[str], jds: list[str]) -> np.ndarray:
        res_word = self.word_vectorizer_.transform(resumes)
        jd_word = self.word_vectorizer_.transform(jds)
        word_cos = _row_cosine_sim(res_word, jd_word)

        res_char = self.char_vectorizer_.transform(resumes)
        jd_char = self.char_vectorizer_.transform(jds)
        char_cos = _row_cosine_sim(res_char, jd_char)

        res_lsa = self.svd_.transform(res_word)
        jd_lsa = self.svd_.transform(jd_word)
        lsa_cos = _row_cosine_sim(res_lsa, jd_lsa)
        lsa_diff = np.abs(res_lsa - jd_lsa)

        struct_rows: list[list[float]] = []
        for idx, (res_text, jd_text) in enumerate(zip(resumes, jds)):
            cached_vals = _cached_structured_row(res_text, jd_text)
            struct_rows.append([
                float(word_cos[idx]),
                float(char_cos[idx]),
                float(lsa_cos[idx]),
                *cached_vals,
            ])

        struct_arr = np.asarray(struct_rows, dtype=np.float64)
        return np.hstack([struct_arr, lsa_diff])

    def transform(self, X: Any) -> np.ndarray:
        resumes, jds = _extract_dataframe_inputs(X)
        raw_matrix = self._compute_raw_features(resumes, jds)
        imputed = self.imputer_.transform(raw_matrix)
        return self.scaler_.transform(imputed)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        n_lsa = self.svd_.n_components
        lsa_names = [f"lsa_abs_diff_{i}" for i in range(n_lsa)]
        return np.asarray(STRUCTURED_FEATURE_NAMES + lsa_names)
