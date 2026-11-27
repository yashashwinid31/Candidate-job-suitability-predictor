"""Automated unit and integration tests for prediction, NLP extraction, and PDF handling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pypdf import PdfWriter
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from predict import extract_text_from_pdf, predict  # noqa: E402
from preprocessing.text_preprocessing import parse_profile  # noqa: E402

REQUIRED_KEYS = {
    "matching_score",
    "suitability",
    "matched_skills",
    "missing_mandatory_requirements",
    "experience_assessment",
    "qualification_assessment",
    "prediction_explanation",
    "information_limitations",
}

VALID_SUITABILITY = {"Unsuitable", "Partially Suitable", "Suitable"}

SAMPLE_JD = """
Job Title: Data Scientist
Department: Data & AI
Mandatory Requirements:
- Minimum 3 years of experience in data science or analytics.
- Must have proficiency in Python, SQL, Machine Learning, and Statistics.
- Bachelor's degree in Computer Science, Statistics, or related field required.
Preferred: PyTorch, AWS, Communication.
"""

STRONG_RESUME = """
PROFESSIONAL SUMMARY
Data Scientist with 4.5 years of experience building production ML models.
Education: M.Tech in Data Science.
Skills: Python 3, PostgreSQL, Machine Learning, Statistics, scikit-learn, pandas, numpy, PyTorch, AWS, Communication.
Worked on churn modeling and NLP pipelines.
"""

WEAK_RESUME = """
PROFESSIONAL SUMMARY
Graphic Designer with 2 years of experience in print layout and event posters.
Education: Diploma in Fine Arts.
Skills: Photoshop, Illustrator, InDesign, Typography, Print Production.
"""


def test_valid_resume_and_jd() -> None:
    res = predict(STRONG_RESUME, SAMPLE_JD)
    assert REQUIRED_KEYS.issubset(res.keys())
    assert 0.0 <= res["matching_score"] <= 100.0
    assert res["suitability"] in VALID_SUITABILITY
    assert res["suitability"] == "Suitable"
    assert "python" in res["matched_skills"]
    assert "sql" in res["matched_skills"]
    assert res["missing_mandatory_requirements"] == []


def test_empty_resume() -> None:
    res = predict("", SAMPLE_JD)
    assert REQUIRED_KEYS.issubset(res.keys())
    assert res["matching_score"] == 0.0
    assert res["suitability"] == "Unsuitable"
    assert res["information_limitations"]


def test_empty_job_description() -> None:
    res = predict(STRONG_RESUME, "   \n  ")
    assert REQUIRED_KEYS.issubset(res.keys())
    assert res["matching_score"] == 0.0
    assert res["suitability"] == "Unsuitable"
    assert res["information_limitations"]


def test_missing_experience_detected_not_confused_with_zero() -> None:
    resume_no_exp = """
    Data Scientist specializing in predictive modeling and analytics.
    Education: B.Tech in Computer Science.
    Skills: Python, SQL, Machine Learning, Statistics, scikit-learn, pandas.
    """
    prof = parse_profile(resume_no_exp, is_job_description=False)
    assert prof.experience_years is None

    res = predict(resume_no_exp, SAMPLE_JD)
    assert any("experience" in lim.lower() for lim in res["information_limitations"])
    assert "unverified" in res["experience_assessment"].lower() or "not state" in res["experience_assessment"].lower()


def test_missing_qualifications_detected() -> None:
    resume_no_edu = """
    Senior Data Scientist with 5 years of industry experience.
    Skills: Python, SQL, Machine Learning, Statistics, PyTorch, AWS.
    """
    prof = parse_profile(resume_no_edu, is_job_description=False)
    assert prof.education_level is None

    res = predict(resume_no_edu, SAMPLE_JD)
    assert any("degree" in lim.lower() or "qualification" in lim.lower() for lim in res["information_limitations"])
    assert "not detected" in res["qualification_assessment"].lower() or "unverified" in res["qualification_assessment"].lower()


def test_unseen_skills_matching() -> None:
    resume_unseen = """
    Analytics Engineer with 4 years of experience.
    Education: B.Tech in Computer Science.
    Skills: Python, SQL, Polars, DuckDB, LangGraph, dbt.
    """
    jd_unseen = """
    Job Title: Modern Data Platform Engineer
    Mandatory Requirements:
    - Minimum 2 years of experience.
    - Must have Python, SQL, Polars, DuckDB, and LangGraph.
    - Bachelor's degree required.
    """
    res = predict(resume_unseen, jd_unseen)
    matched_low = {s.lower() for s in res["matched_skills"]}
    assert "polars" in matched_low
    assert "duckdb" in matched_low
    assert "langgraph" in matched_low
    assert res["matching_score"] >= 50.0


def test_unseen_job_role_handling() -> None:
    resume_bio = """
    Bioinformatics Specialist with 4 years of experience in genomic pipelines.
    Education: M.Sc in Bioinformatics.
    Skills: Python, R Programming, Statistics, Nextflow, Bioconductor, SQL, Communication.
    """
    jd_bio = """
    Job Title: Computational Genomics Scientist
    Mandatory Requirements:
    - Minimum 3 years of experience.
    - Must have Python, Statistics, Nextflow, and Bioconductor.
    - Master's degree required.
    """
    res = predict(resume_bio, jd_bio)
    assert res["suitability"] in {"Partially Suitable", "Suitable"}
    assert "nextflow" in {s.lower() for s in res["matched_skills"]}
    assert res["matching_score"] > 40.0


def _build_minimal_text_pdf(text: str) -> bytes:
    """Create a valid single-page PDF 1.4 byte payload containing selectable text."""
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1") + stream + b"\nendstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)


def test_invalid_and_valid_pdf_extraction(tmp_path: Path) -> None:
    # 1. Corrupt PDF bytes
    text_bad, warns_bad = extract_text_from_pdf(b"not-a-valid-pdf-stream")
    assert text_bad == ""
    assert warns_bad

    # 2. Empty bytes
    text_empty, warns_empty = extract_text_from_pdf(b"")
    assert text_empty == ""
    assert warns_empty

    # 3. Blank / scanned-like PDF (page with no selectable text)
    blank_pdf_path = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with open(blank_pdf_path, "wb") as f:
        writer.write(f)
    text_scan, warns_scan = extract_text_from_pdf(blank_pdf_path)
    assert text_scan == ""
    assert warns_scan

    # 4. Valid text PDF
    valid_pdf_path = tmp_path / "valid_resume.pdf"
    valid_pdf_path.write_bytes(
        _build_minimal_text_pdf(
            "Data Scientist with 4 years of experience in Python SQL Machine Learning and Statistics."
        )
    )
    text_ok, warns_ok = extract_text_from_pdf(valid_pdf_path)
    assert "Python" in text_ok
    assert warns_ok == []


def test_json_serialization() -> None:
    res = predict(STRONG_RESUME, SAMPLE_JD)
    serialized = json.dumps(res)
    deserialized = json.loads(serialized)
    assert deserialized["suitability"] == res["suitability"]
    assert deserialized["matching_score"] == res["matching_score"]


def test_prediction_consistency_and_monotonicity() -> None:
    res1 = predict(STRONG_RESUME, SAMPLE_JD)
    res2 = predict(STRONG_RESUME, SAMPLE_JD)
    assert res1 == res2

    res_weak = predict(WEAK_RESUME, SAMPLE_JD)
    assert res1["matching_score"] > res_weak["matching_score"]
    assert res_weak["suitability"] in {"Unsuitable", "Partially Suitable"}
