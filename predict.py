"""Inference API and PyMuPDF resume extraction for candidate-job suitability."""

from __future__ import annotations

import functools
import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from preprocessing.feature_engineering import compute_pair_diagnostics

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_model.joblib"
DEFAULT_META_PATH = Path(__file__).resolve().parent / "models" / "model_metadata.json"

SUITABILITY_LABELS: dict[int, str] = {
    0: "Unsuitable",
    1: "Partially Suitable",
    2: "Suitable",
}


@functools.lru_cache(maxsize=4)
def _load_model(model_path: str) -> Any:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at '{path}'. Run `python train.py` first."
        )
    return joblib.load(path)


@functools.lru_cache(maxsize=4)
def _load_metadata(meta_path: str) -> dict[str, Any]:
    path = Path(meta_path)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _try_extract_with_pymupdf(source: bytes | bytearray | str | Path) -> tuple[str | None, list[str]]:
    """Attempt PDF extraction via PyMuPDF; return (None, []) if PyMuPDF DLL is unavailable."""
    try:
        import pymupdf  # type: ignore import-outside-toplevel
    except (ImportError, OSError):
        return None, []

    if isinstance(source, (bytes, bytearray)):
        doc = pymupdf.open(stream=bytes(source), filetype="pdf")
    else:
        doc = pymupdf.open(str(source))

    pages_text: list[str] = []
    with doc:
        if len(doc) == 0:
            return "", ["PDF contains zero pages."]
        for page in doc:
            txt = page.get_text("text") or ""
            if txt.strip():
                pages_text.append(txt.strip())
    return "\n\n".join(pages_text).strip(), []


def extract_text_from_pdf(source: bytes | bytearray | str | Path) -> tuple[str, list[str]]:
    """Extract text from a PDF file path or raw bytes using PyMuPDF with pypdf fallback.

    Returns (extracted_text, warnings_list). Never raises on corrupt, blocked-DLL,
    or scanned PDFs; instead returns empty text and clear diagnostic warnings.
    """
    warnings: list[str] = []
    try:
        if isinstance(source, (bytes, bytearray)):
            if not source:
                return "", ["Uploaded PDF file is empty (0 bytes)."]
        elif isinstance(source, (str, Path)):
            p = Path(source)
            if not p.exists() or not p.is_file():
                return "", [f"PDF file not found: {p}"]
        else:
            return "", ["Unsupported PDF input type."]

        combined, early_warnings = _try_extract_with_pymupdf(source)
        if early_warnings:
            return "", early_warnings

        if combined is None:
            # Fallback to pure-Python pypdf if PyMuPDF native DLL is blocked or absent
            try:
                from pypdf import PdfReader  # type: ignore import-outside-toplevel
            except ImportError:
                return "", [
                    "PDF extraction library (pymupdf/pypdf) is unavailable in this Python environment. "
                    "Install dependencies via `pip install -r requirements.txt` or paste resume text manually."
                ]
            reader = PdfReader(io.BytesIO(bytes(source)) if isinstance(source, (bytes, bytearray)) else str(source))
            if len(reader.pages) == 0:
                return "", ["PDF contains zero pages."]
            pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
            combined = "\n\n".join([t for t in pages_text if t]).strip()

        if not combined or len(combined.split()) < 10:
            warnings.append(
                "Little or no selectable text could be extracted from the PDF "
                "(it may be a scanned image-only PDF). Please paste resume text manually "
                "or upload a text-selectable PDF."
            )
            return combined, warnings

        return combined, warnings
    except Exception as exc:  # noqa: BLE001 - graceful handling of corrupted PDFs
        return "", [f"Failed to parse PDF document ({type(exc).__name__}: {exc})."]


def _format_confidence(probs: np.ndarray, is_sparse: bool) -> dict[str, Any]:
    p0, p1, p2 = float(probs[0]), float(probs[1]), float(probs[2])
    sorted_p = sorted([p0, p1, p2], reverse=True)
    top_p = sorted_p[0]
    margin = top_p - sorted_p[1]

    if is_sparse:
        level = "Low"
    elif top_p >= 0.75 and margin >= 0.30:
        level = "High"
    elif top_p >= 0.52 and margin >= 0.12:
        level = "Moderate"
    else:
        level = "Low"

    return {
        "confidence_level": level,
        "predicted_class_score": round(top_p, 4),
        "decision_margin": round(margin, 4),
        "class_probabilities": {
            "Unsuitable": round(p0, 4),
            "Partially Suitable": round(p1, 4),
            "Suitable": round(p2, 4),
        },
        "calibration_note": (
            "Model class scores reflect uncalibrated relative classifier confidence "
            "on synthetic training patterns, not true real-world hiring probability."
        ),
    }


def predict(
    resume: Any,
    job_description: Any,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Predict candidate-job suitability and return a JSON-serializable dictionary.

    Matching score calculation:
        `matching_score = round(100.0 * (0.0 * P(Unsuitable) + 0.5 * P(Partial) + 1.0 * P(Suitable)), 1)`
        computed from the trained ML pipeline's class probability distribution.
    """
    res_str = resume.strip() if isinstance(resume, str) else ""
    jd_str = job_description.strip() if isinstance(job_description, str) else ""

    limitations: list[str] = []
    if not isinstance(resume, str) or not res_str:
        limitations.append("Resume input is empty or invalid; evaluation cannot be performed reliably.")
    if not isinstance(job_description, str) or not jd_str:
        limitations.append("Job description input is empty or invalid; evaluation cannot be performed reliably.")

    if not res_str or not jd_str:
        return {
            "matching_score": 0.0,
            "suitability": "Unsuitable",
            "matched_skills": [],
            "missing_mandatory_requirements": [],
            "experience_assessment": "Cannot assess experience because required input text is missing.",
            "qualification_assessment": "Cannot assess qualifications because required input text is missing.",
            "prediction_explanation": [
                "Input validation failed: both a non-empty resume and job description are required."
            ],
            "information_limitations": limitations,
            "model_confidence": {
                "confidence_level": "Low",
                "predicted_class_score": 0.0,
                "decision_margin": 0.0,
                "class_probabilities": {
                    "Unsuitable": 1.0,
                    "Partially Suitable": 0.0,
                    "Suitable": 0.0,
                },
                "calibration_note": (
                    "Empty or invalid input defaults to 0 score with Low confidence."
                ),
            },
        }

    # Warn if inputs are too short to support meaningful NLP matching
    res_words = len(res_str.split())
    jd_words = len(jd_str.split())
    if res_words < 8 or jd_words < 8:
        limitations.append(
            f"Input text is very short (resume: {res_words} words, JD: {jd_words} words); "
            "prediction reliability is reduced."
        )

    model = _load_model(str(Path(model_path).resolve()))
    meta = _load_metadata(str(DEFAULT_META_PATH.resolve()))
    model_name = meta.get("selected_model", type(model.named_steps["clf"]).__name__)

    pair_df = pd.DataFrame([{"resume_text": res_str, "job_description": jd_str}])
    probs = np.asarray(model.predict_proba(pair_df)[0], dtype=float)
    pred_class = int(np.argmax(probs))

    # Expected ordinal score in [0, 100] derived from ML probabilities
    matching_score = round(float(np.clip(100.0 * (0.5 * probs[1] + 1.0 * probs[2]), 0.0, 100.0)), 1)

    diag = compute_pair_diagnostics(res_str, jd_str)
    all_limitations = list(dict.fromkeys(limitations + diag["information_limitations"]))

    # Guardrail against misleading confidence on extremely sparse/placeholder resumes
    is_very_sparse = res_words < 8 or jd_words < 8
    if res_words < 5:
        pred_class = 0
        matching_score = min(matching_score, 15.0)
        all_limitations.append(
            "Resume contains fewer than 5 words; cannot verify candidate suitability."
        )

    suitability = SUITABILITY_LABELS[pred_class]
    confidence_info = _format_confidence(probs, is_sparse=(diag["resume_is_sparse"] > 0.5 or is_very_sparse))

    # Build transparent human-readable explanation
    explanations: list[str] = [
        f"ML Classifier ({model_name}) predicted '{suitability}' with matching score {matching_score}/100 "
        f"(confidence: {confidence_info['confidence_level']}, uncalibrated class scores: "
        f"Unsuitable={probs[0]:.2f}, Partial={probs[1]:.2f}, Suitable={probs[2]:.2f})."
    ]

    if diag["matched_skills"]:
        unseen_note = (
            f" (including open-vocabulary/unseen matches: {', '.join(diag['matched_unseen'])})"
            if diag["matched_unseen"]
            else ""
        )
        explanations.append(
            f"Matched {len(diag['matched_skills'])} relevant skill(s): "
            f"{', '.join(diag['matched_skills'][:12])}{unseen_note}."
        )
    else:
        explanations.append(
            "No exact canonical or extracted JD skills were matched in the resume text; "
            "evaluation relies on contextual text similarity and requires manual review if skills use non-standard phrasing."
        )

    if diag["missing_mandatory_requirements"]:
        explanations.append(
            f"Mandatory JD requirements not detected in resume: "
            f"{', '.join(diag['missing_mandatory_requirements'])} "
            "(undetected terms may reflect resume omission rather than confirmed lack of skill)."
        )
    else:
        explanations.append("All detected mandatory job requirements were matched in the resume.")

    explanations.append(f"Experience: {diag['experience_assessment']}")
    explanations.append(f"Qualification: {diag['qualification_assessment']}")

    if confidence_info["decision_margin"] < 0.15:
        explanations.append(
            "Borderline prediction: top two suitability classes have close uncalibrated scores; "
            "human review is recommended."
        )

    return {
        "matching_score": float(matching_score),
        "suitability": suitability,
        "matched_skills": [str(s) for s in diag["matched_skills"]],
        "missing_mandatory_requirements": [str(s) for s in diag["missing_mandatory_requirements"]],
        "experience_assessment": str(diag["experience_assessment"]),
        "qualification_assessment": str(diag["qualification_assessment"]),
        "prediction_explanation": explanations,
        "information_limitations": all_limitations,
        "model_confidence": confidence_info,
    }
