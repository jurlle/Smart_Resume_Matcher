"""
Smart Resume Matcher - Streamlit interface (app.py)

This is the entry point of the project. It connects all the modules together:
    1. The user pastes a job description and uploads resumes (PDF).
    2. The app validates the input and extracts the text from each PDF.
    3. The text is cleaned and transformed (src/resume_processing.py).
    4. The AI model ranks the candidates (src/ai_matcher.py).
    5. The results are shown as a table and a chart, and can be exported to CSV.

Run with:
    streamlit run app.py
"""

import logging
import os

import matplotlib.pyplot as plt
import pandas as pd
import pdfplumber
import streamlit as st

from config import DATA_PATH, MAX_FILE_SIZE_MB, MIN_JOB_DESCRIPTION_WORDS
from src.data_processor import load_and_validate_data
from src.ai_matcher import calculate_matching_scores, top_matching_terms
from src.resume_processing import clean_resume_text, transform_resume_text, visualize_categories

# ---------------------------------------------------------------------------
# 1) Logging: every important event is saved in logs/app.log
# ---------------------------------------------------------------------------
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/app.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("app")

# ---------------------------------------------------------------------------
# 2) Helper functions
# ---------------------------------------------------------------------------
def extract_text_from_pdf(uploaded_file) -> str:
    """Read all pages of an uploaded PDF file and return its text.

    Returns an empty string if the PDF cannot be read or has no text
    (for example, a scanned image).
    """
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            pages_text = [page.extract_text() or "" for page in pdf.pages]
        return "\n".join(pages_text).strip()
    except Exception as error:
        logger.error("Could not read PDF '%s': %s", uploaded_file.name, error)
        return ""


def prepare_text(text: str) -> str:
    """Clean and transform text using the functions of the processing module.

    If the transformation step fails (for example, NLTK data is missing),
    we fall back to the cleaned text so the app keeps working.
    """
    cleaned = clean_resume_text(text)
    try:
        return transform_resume_text(cleaned)
    except Exception as error:
        logger.warning("Transform step failed, using cleaned text only: %s", error)
        return cleaned


def validate_inputs(job_description: str, uploaded_files: list) -> list[str]:
    """Check the user's input and return a list of error messages.

    An empty list means the input is valid.
    """
    errors = []

    if not job_description.strip():
        errors.append("Please enter a job description.")
    elif len(job_description.split()) < MIN_JOB_DESCRIPTION_WORDS:
        errors.append(
            f"The job description is too short. Please write at least "
            f"{MIN_JOB_DESCRIPTION_WORDS} words."
        )

    if not uploaded_files:
        errors.append("Please upload at least one resume (PDF).")

    return errors


def process_resumes(uploaded_files: list) -> tuple[list[dict], list[str]]:
    """Extract and prepare the text of every uploaded resume.

    Returns:
        resumes_data: list of {"candidate_name", "cleaned_text"} for valid files
        skipped: list of messages about files that could not be used
    """
    resumes_data = []
    skipped = []

    for file in uploaded_files:
        # Check the file extension
        if not file.name.lower().endswith(".pdf"):
            skipped.append(f"{file.name}: not a PDF file.")
            continue

        # Check the file size
        size_mb = file.size / (1024 * 1024)
        if size_mb > MAX_FILE_SIZE_MB:
            skipped.append(f"{file.name}: larger than {MAX_FILE_SIZE_MB} MB.")
            continue

        # Extract the text
        raw_text = extract_text_from_pdf(file)
        if not raw_text:
            skipped.append(f"{file.name}: no readable text (it may be scanned or damaged).")
            continue

        candidate_name = os.path.splitext(file.name)[0]
        resumes_data.append({
            "candidate_name": candidate_name,
            "cleaned_text": prepare_text(raw_text),
        })

    logger.info("Processed %d resumes, skipped %d.", len(resumes_data), len(skipped))
    return resumes_data, skipped


def plot_scores(results: pd.DataFrame, top_n: int = 10):
    """Create a horizontal bar chart of the top candidates' matching scores."""
    top = results.head(top_n).iloc[::-1]  # reverse so the best is at the top

    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.5 * len(top))))
    ax.barh(top["Candidate"], top["Matching_Score"], color="#2E86AB")
    ax.set_xlabel("Matching Score (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Candidates Ranked by Matching Score")

    for i, score in enumerate(top["Matching_Score"]):
        ax.text(score + 1, i, f"{score:.1f}%", va="center")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3) The two tabs of the app: Match Resumes + Dataset Insights
# ---------------------------------------------------------------------------
@st.cache_data
def load_dataset():
    """Load the resume dataset once and keep it in memory (cache)."""
    return load_and_validate_data(DATA_PATH, required_columns=["Resume_str", "Category"])


def render_insights_tab() -> None:
    """Show exploration statistics and charts of the resume dataset."""
    st.subheader("📊 Dataset Insights")
    st.caption(
        "Exploration of the Kaggle Resume Dataset used in this project "
        "(Load → Validate → Explore → Visualize)."
    )

    df = load_dataset()
    if df is None:
        st.error(f"The dataset could not be loaded from '{DATA_PATH}'. Check the path in config.py.")
        return

    lengths = df["Resume_str"].fillna("").astype(str).str.split().str.len()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Resumes", len(df))
    col2.metric("Categories", df["Category"].nunique())
    col3.metric("Missing resume texts", int(df["Resume_str"].isna().sum()))
    col4.metric("Duplicate resume texts", int(df["Resume_str"].duplicated().sum()))

    st.markdown("**Number of resumes per category**")
    visualize_categories(df)  # draws the chart with seaborn
    st.pyplot(plt.gcf())
    plt.close()

    st.markdown("**Resume length (number of words)**")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(lengths, bins=40, color="#2E86AB", edgecolor="white")
    ax.set_xlabel("Number of words")
    ax.set_ylabel("Number of resumes")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.write(
        f"Average resume length: **{lengths.mean():.0f} words** "
        f"(shortest {lengths.min()}, longest {lengths.max()})."
    )

    with st.expander("Preview the data"):
        st.dataframe(df[["Category", "Resume_str"]].head(20), use_container_width=True)


def render_matching_tab() -> None:
    """The main screen: job description + resumes -> ranked candidates."""
    job_description = st.text_area(
        "Job Description",
        height=200,
        placeholder="Example: We are looking for a financial analyst with experience in Excel, financial modeling...",
    )

    uploaded_files = st.file_uploader(
        "Upload Resumes (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    # ---------------------------------------------------------------------------
    # When the button is clicked: validate -> process -> AI -> save results
    # ---------------------------------------------------------------------------
    if st.button("Analyze & Match", type="primary"):
        errors = validate_inputs(job_description, uploaded_files)

        if errors:
            for message in errors:
                st.error(message)
            logger.warning("Invalid input: %s", errors)
            st.session_state.pop("results", None)
        else:
            try:
                with st.spinner("Reading and analyzing resumes..."):
                    resumes_data, skipped = process_resumes(uploaded_files)

                    if not resumes_data:
                        st.error("None of the uploaded files could be read. Please upload valid PDF resumes.")
                        st.session_state.pop("results", None)
                    else:
                        job_text = prepare_text(job_description)
                        results = calculate_matching_scores(job_text, resumes_data)

                        # Save everything so it stays on screen after the page reruns
                        st.session_state["results"] = results
                        st.session_state["resumes_data"] = resumes_data
                        st.session_state["job_text"] = job_text
                        st.session_state["skipped"] = skipped
                        logger.info("Matching completed for %d candidates.", len(results))

            except Exception as error:
                logger.exception("Unexpected error during analysis")
                st.error(f"Something went wrong while analyzing the resumes: {error}")
                st.session_state.pop("results", None)

    # ---------------------------------------------------------------------------
    # Show the results
    # ---------------------------------------------------------------------------
    if "results" in st.session_state:
        results = st.session_state["results"]
        resumes_data = st.session_state["resumes_data"]
        job_text = st.session_state["job_text"]

        for message in st.session_state.get("skipped", []):
            st.warning(f"Skipped: {message}")

        st.subheader("🏆 Results")

        best = results.iloc[0]
        col1, col2, col3 = st.columns(3)
        col1.metric("Resumes analyzed", len(results))
        col2.metric("Best candidate", best["Candidate"])
        col3.metric("Best score", f"{best['Matching_Score']:.1f}%")

        # Table with a rank column starting at 1
        table = results.copy()
        table.index = range(1, len(table) + 1)
        table.index.name = "Rank"
        st.dataframe(table, use_container_width=True)

        # Chart
        st.pyplot(plot_scores(results))

        # Why did each candidate get this score?
        st.subheader("🔍 Why this score?")
        st.caption("The words shared between the job description and each resume that added most to the score.")
        texts_by_name = {r["candidate_name"]: r["cleaned_text"] for r in resumes_data}
        for name in results["Candidate"].head(5):
            with st.expander(name):
                terms = top_matching_terms(job_text, texts_by_name[name], top_n=10)
                if terms:
                    st.write(", ".join(term for term, _ in terms))
                else:
                    st.write("No shared important words were found.")

        # Export to CSV
        st.download_button(
            label="⬇️ Download results (CSV)",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="matching_results.csv",
            mime="text/csv",
        )



# ---------------------------------------------------------------------------
# 4) The page: title, sidebar and tabs
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Smart Resume Matcher", page_icon="📄", layout="wide")

st.title("📄 Smart Resume Matcher")
st.write(
    "Paste a job description, upload candidates' resumes (PDF), "
    "and the system will rank them by how well they match the job."
)

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. Paste the job description\n"
        "2. Upload one or more resumes (PDF)\n"
        "3. Click **Analyze & Match**\n\n"
        "The score is based on **TF-IDF** and **Cosine Similarity**: "
        "it measures how many important words the resume shares with the job description."
    )
    st.info(
        "The score is a helper for recruiters, not a final decision. "
        "Always review the resumes yourself."
    )


tab_match, tab_insights = st.tabs(["🎯 Match Resumes", "📊 Dataset Insights"])
with tab_match:
    render_matching_tab()
with tab_insights:
    render_insights_tab()