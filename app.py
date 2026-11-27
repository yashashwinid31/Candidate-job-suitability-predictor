"""Streamlit web application for Candidate-Job Suitability Prediction."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from predict import DEFAULT_META_PATH, extract_text_from_pdf, predict

st.set_page_config(
    page_title="Candidate-job suitability predictor",
    page_icon=":material/analytics:",
    layout="wide",
)

SAMPLE_CASES: dict[str, tuple[str, str]] = {
    "Technical match (ML Engineer)": (
        "PROFESSIONAL SUMMARY\n"
        "Machine Learning Engineer with 4 years of production experience building NLP and tabular ML pipelines.\n"
        "Skills: Python 3, scikit-learn, PyTorch, Docker, Kubernetes (k8s), FastAPI, Git, CI/CD, AWS, SQL.\n"
        "Education: B.Tech in Computer Science.\n"
        "Experience:\n"
        "- Built and deployed REST APIs for document classification models using FastAPI and Docker (2022 - Present).",
        "Job Title: Machine Learning Engineer\n"
        "Mandatory Requirements:\n"
        "- Minimum 3 years of relevant experience.\n"
        "- Must have Python, Machine Learning, Docker, and Git.\n"
        "- Bachelor's degree in Computer Science or related field required.\n"
        "Preferred: PyTorch, Kubernetes, AWS, CI/CD.",
    ),
    "Non-technical match (Financial Analyst)": (
        "Candidate Profile: Financial Analyst\n"
        "Experience: 3.5 years in corporate FP&A and financial reporting.\n"
        "Education: MBA in Finance.\n"
        "Skills: Financial Modeling, DCF Valuation, Microsoft Excel, Accounting, GAAP, Budgeting & Forecasting, SQL, Power BI, Communication.\n",
        "Position: Financial Analyst\n"
        "Experience Needed: 2-4 years\n"
        "Education: Bachelor's degree in Finance or Accounting required.\n"
        "Mandatory Requirements: Financial Modeling, Excel, Accounting, Budgeting.\n"
        "Preferred: Power BI, SQL, Stakeholder Management.",
    ),
    "Unseen skills & missing degree": (
        "Data Platform Specialist with 3 years of experience.\n"
        "Tools & Stack: Polars, DuckDB, dbt, Python, PostgreSQL, Airflow, Git.\n"
        "Built automated analytics pipelines and collaborated with product teams.",
        "Job Title: Analytics Engineer\n"
        "Mandatory Requirements:\n"
        "- Minimum 2 years of experience.\n"
        "- Must have proficiency in Polars, DuckDB, Python, and SQL.\n"
        "- Bachelor's degree required.",
    ),
}


def _init_state() -> None:
    st.session_state.setdefault("resume_text", "")
    st.session_state.setdefault("jd_text", "")
    st.session_state.setdefault("prediction_result", None)
    st.session_state.setdefault("pdf_warnings", [])
    st.session_state.setdefault("last_uploaded_key", None)
    st.session_state.setdefault("uploader_version", 0)


@st.cache_data(ttl="10m", max_entries=4)
def _load_model_summary() -> tuple[dict, pd.DataFrame | None]:
    meta: dict = {}
    if DEFAULT_META_PATH.exists():
        with open(DEFAULT_META_PATH, encoding="utf-8") as f:
            meta = json.load(f)
    comp_path = Path(__file__).resolve().parent / "results" / "model_comparison.csv"
    comp_df = pd.read_csv(comp_path) if comp_path.exists() else None
    return meta, comp_df


def _clear_inputs() -> None:
    st.session_state["resume_text"] = ""
    st.session_state["jd_text"] = ""
    st.session_state["prediction_result"] = None
    st.session_state["pdf_warnings"] = []
    st.session_state["last_uploaded_key"] = None
    st.session_state["uploader_version"] += 1


def _load_sample(name: str) -> None:
    res, jd = SAMPLE_CASES[name]
    st.session_state["resume_text"] = res
    st.session_state["jd_text"] = jd
    st.session_state["prediction_result"] = None
    st.session_state["pdf_warnings"] = []


_init_state()
model_meta, comparison_df = _load_model_summary()

st.title("Candidate-job suitability prediction system")
st.caption(
    "Machine learning and NLP screening assistant evaluating skill alignment, mandatory requirements, "
    "experience, qualifications, and contextual similarity while flagging missing information."
)

with st.sidebar:
    st.subheader("Quick sample presets")
    for sample_name in SAMPLE_CASES:
        st.button(
            sample_name,
            key=f"sample_{sample_name}",
            on_click=_load_sample,
            args=(sample_name,),
            icon=":material/content_paste:",
            width="stretch",
        )

    if model_meta:
        st.subheader("Active model summary")
        st.metric("Selected model", model_meta.get("selected_model", "N/A"))
        st.metric("CV Macro-F1", f"{model_meta.get('cv_macro_f1', 0.0):.3f}")
        st.metric("Test Macro-F1", f"{model_meta.get('test_macro_f1', 0.0):.3f}")
        st.caption(
            "Trained on reproducible synthetic data (SEED=42). "
            "Synthetic metrics do not establish real-world hiring performance."
        )

screen_tab, benchmark_tab = st.tabs(
    ["Candidate screening", "Model benchmark"],
    on_change="rerun",
)

with screen_tab:
    col_res, col_jd = st.columns(2, gap="large")

    with col_res:
        with st.container(border=True):
            st.subheader("Candidate resume")
            uploaded_pdf = st.file_uploader(
                "Upload resume PDF (optional)",
                type=["pdf"],
                key=f"pdf_uploader_{st.session_state['uploader_version']}",
                help="Text is extracted with PyMuPDF. Invalid or scanned image-only PDFs are handled safely.",
            )
            if uploaded_pdf is not None:
                file_sig = f"{uploaded_pdf.name}:{uploaded_pdf.size}"
                if st.session_state["last_uploaded_key"] != file_sig:
                    with st.spinner("Extracting text from PDF..."):
                        extracted, pdf_warns = extract_text_from_pdf(uploaded_pdf.getvalue())
                    st.session_state["last_uploaded_key"] = file_sig
                    st.session_state["pdf_warnings"] = pdf_warns
                    if extracted:
                        st.session_state["resume_text"] = extracted
                        st.toast(f"Extracted text from {uploaded_pdf.name}", icon=":material/check_circle:")

            for warn in st.session_state["pdf_warnings"]:
                st.warning(warn, icon=":material/warning:")

            st.text_area(
                "Resume text",
                key="resume_text",
                height=260,
                placeholder="Upload a PDF above or paste the candidate's resume text here...",
            )

    with col_jd:
        with st.container(border=True):
            st.subheader("Job description")
            st.caption("Supports both technical and non-technical roles, including unfamiliar tools and synonyms.")
            st.text_area(
                "Job description text",
                key="jd_text",
                height=345,
                placeholder="Paste the full job description including mandatory skills, experience, and education...",
            )

    with st.container(horizontal=True, horizontal_alignment="left"):
        evaluate_clicked = st.button(
            "Evaluate candidate",
            type="primary",
            icon=":material/analytics:",
        )
        st.button(
            "Clear inputs",
            icon=":material/delete_sweep:",
            on_click=_clear_inputs,
        )

    if evaluate_clicked:
        res_input = st.session_state["resume_text"].strip()
        jd_input = st.session_state["jd_text"].strip()
        if not res_input or not jd_input:
            st.error(
                "Please provide both a candidate resume (via PDF upload or text) and a job description before evaluating.",
                icon=":material/error:",
            )
        else:
            with st.spinner("Analyzing skills, requirements, and suitability..."):
                try:
                    st.session_state["prediction_result"] = predict(res_input, jd_input)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Evaluation failed: {exc}", icon=":material/error:")

    result = st.session_state.get("prediction_result")
    if result is not None:
        st.subheader("Evaluation results")
        suitability = result["suitability"]
        badge_color = {
            "Suitable": "green",
            "Partially Suitable": "orange",
            "Unsuitable": "red",
        }.get(suitability, "gray")

        conf = result.get("model_confidence", {})
        probs = conf.get("class_probabilities", {})

        with st.container(border=True):
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Matching score", f"{result['matching_score']} / 100")
            with m2:
                st.markdown("**Suitability category**")
                st.badge(suitability, color=badge_color)
            with m3:
                st.metric(
                    "Model confidence",
                    conf.get("confidence_level", "N/A"),
                    delta=f"Margin: {conf.get('decision_margin', 0.0):.2f}",
                )

            if probs:
                st.caption(
                    f"Uncalibrated class scores — Unsuitable: {probs.get('Unsuitable', 0):.2f} | "
                    f"Partially Suitable: {probs.get('Partially Suitable', 0):.2f} | "
                    f"Suitable: {probs.get('Suitable', 0):.2f}. "
                    f"{conf.get('calibration_note', '')}"
                )

        c_skills, c_missing = st.columns(2, gap="large")
        with c_skills:
            with st.container(border=True):
                st.markdown("**Matched skills**")
                if result["matched_skills"]:
                    st.write(", ".join(f"`{sk}`" for sk in result["matched_skills"]))
                else:
                    st.caption("No canonical or extracted job skills were matched.")

        with c_missing:
            with st.container(border=True):
                st.markdown("**Missing mandatory requirements (not detected in resume)**")
                if result["missing_mandatory_requirements"]:
                    st.write(", ".join(f"`{sk}`" for sk in result["missing_mandatory_requirements"]))
                    st.caption("Note: Undetected skills may reflect resume omission rather than confirmed absence.")
                else:
                    st.success("All detected mandatory requirements were matched.", icon=":material/check_circle:")

        c_exp, c_edu = st.columns(2, gap="large")
        with c_exp:
            with st.container(border=True):
                st.markdown("**Experience assessment**")
                st.write(result["experience_assessment"])
        with c_edu:
            with st.container(border=True):
                st.markdown("**Qualification assessment**")
                st.write(result["qualification_assessment"])

        with st.container(border=True):
            st.markdown("**Prediction explanation**")
            for line in result["prediction_explanation"]:
                st.markdown(f"- {line}")

            if result["information_limitations"]:
                st.markdown("**Information limitations & uncertainty notes**")
                for lim in result["information_limitations"]:
                    st.warning(lim, icon=":material/info:")

        st.download_button(
            "Download results as JSON",
            data=json.dumps(result, indent=2),
            file_name="suitability_prediction.json",
            mime="application/json",
            icon=":material/download:",
        )

if benchmark_tab.open:
    with benchmark_tab:
        if comparison_df is not None:
            st.subheader("Cross-validation & test set model comparison")
            st.dataframe(comparison_df, hide_index=True)
            comp_fig = Path(__file__).resolve().parent / "results" / "figures" / "07_model_comparison.png"
            cm_fig = Path(__file__).resolve().parent / "results" / "figures" / "08_confusion_matrices.png"
            if comp_fig.exists():
                st.image(str(comp_fig), caption="Held-out test set metrics across models")
            if cm_fig.exists():
                st.image(str(cm_fig), caption="Confusion matrices on held-out test set")
        else:
            st.info("Run `python train.py` to generate model comparison artifacts.")
