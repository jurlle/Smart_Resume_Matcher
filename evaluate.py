"""
Evaluation of the resume matching model on the Kaggle dataset.

The dataset has no human scores for "resume X fits job Y", so we use the
resume Category as an indirect ground truth:
    - for each tested category we write one job description,
    - we rank a sample of resumes from ALL categories against it,
    - a top result is correct if the resume belongs to that category.

Metrics:
    - Precision@10 : how many of the top 10 resumes have the right category
    - R-precision  : precision at k = number of relevant resumes in the sample
    - Top-1 hit    : is the best-ranked resume from the right category?
    - Random baseline: the precision we would get by choosing resumes at random

Outputs:
    - outputs/evaluation_results.csv  (one row per job description)
    - outputs/evaluation_errors.csv   (wrong resumes found in the top 10)
"""

import logging
import os

import pandas as pd

from config import DATA_PATH
from src.ai_matcher import calculate_matching_scores, top_matching_terms
from src.data_processor import load_and_validate_data
from src.resume_processing import clean_resume_text, transform_resume_text

OUTPUT_DIR = "outputs"
RESUMES_PER_CATEGORY = 20   # sample size per category (keeps the run fast)
K = 10                      # we measure precision in the top K results
RANDOM_STATE = 42           # makes the sample (and the results) reproducible

# One job description per tested category, written in our own words.
JOB_DESCRIPTIONS = {
    "ACCOUNTANT": (
        "We are looking for an accountant to prepare financial statements, manage "
        "accounts payable and receivable, reconcile bank accounts, handle tax "
        "filings and support audits using accounting software."
    ),
    "HR": (
        "We need an HR specialist to manage recruitment, interview candidates, "
        "handle onboarding of new employees, administer payroll and benefits, and "
        "support employee relations and HR policies."
    ),
    "CHEF": (
        "We are hiring a chef to plan menus, prepare and cook dishes, manage the "
        "kitchen staff, control food costs and inventory, and maintain food safety "
        "and sanitation standards."
    ),
    "INFORMATION-TECHNOLOGY": (
        "We need an IT professional to maintain networks and servers, provide "
        "technical support, administer databases, troubleshoot software and "
        "hardware problems, and manage system security."
    ),
    "HEALTHCARE": (
        "We are hiring a healthcare professional to provide patient care, monitor "
        "vital signs, administer medication, maintain medical records and work "
        "with doctors and nurses in a clinical setting."
    ),
    "ENGINEERING": (
        "We are looking for an engineer to design and develop mechanical and "
        "electrical systems, create technical drawings, test prototypes, manage "
        "engineering projects and ensure quality standards."
    ),
    "FINANCE": (
        "We need a finance professional to analyze financial data, build budgets "
        "and forecasts, prepare financial reports, evaluate investments and "
        "support management with financial planning."
    ),
    "BANKING": (
        "We are hiring a banking officer to serve customers, process deposits and "
        "loans, assess credit and risk, ensure compliance with banking regulations "
        "and promote banking products."
    ),
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("evaluate")


def prepare_text(text: str) -> str:
    """Same preparation as the app: clean, then transform."""
    return transform_resume_text(clean_resume_text(text))


def build_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Remove bad rows and take an equal random sample from every category."""
    df = df.dropna(subset=["Resume_str"]).drop_duplicates(subset=["Resume_str"]).copy()
    df["cleaned_text"] = df["Resume_str"].apply(clean_resume_text)
    df = df[df["cleaned_text"].str.len() > 0]  # drop empty resumes

    parts = [
        group.sample(n=min(RESUMES_PER_CATEGORY, len(group)), random_state=RANDOM_STATE)
        for _, group in df.groupby("Category")
    ]
    sample = pd.concat(parts).copy()

    sample["processed_text"] = sample["cleaned_text"].apply(transform_resume_text)
    return sample[sample["processed_text"].str.len() > 0]


def evaluate(sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank the sample for every job description and compute the metrics."""
    # The candidate name keeps the category, so we can check the answer later.
    resumes_data = [
        {"candidate_name": f"{row.Category}|{row.ID}", "cleaned_text": row.processed_text}
        for row in sample.itertuples()
    ]
    text_by_name = {r["candidate_name"]: r["cleaned_text"] for r in resumes_data}
    available = set(sample["Category"].unique())

    result_rows, error_rows = [], []

    for category, job_description in JOB_DESCRIPTIONS.items():
        if category not in available:
            logger.warning("Category '%s' not found in the dataset, skipped.", category)
            continue

        job_text = prepare_text(job_description)
        ranking = calculate_matching_scores(job_text, resumes_data)
        ranking["Category"] = ranking["Candidate"].str.split("|").str[0]

        n_relevant = int((sample["Category"] == category).sum())
        top_k = ranking.head(K)
        precision_at_k = (top_k["Category"] == category).mean()
        r_precision = (ranking.head(n_relevant)["Category"] == category).mean()
        top1_hit = ranking.iloc[0]["Category"] == category
        random_baseline = n_relevant / len(ranking)

        wrong = top_k[top_k["Category"] != category]
        confused_with = wrong["Category"].value_counts().to_dict()

        result_rows.append({
            "Job_Category": category,
            f"Precision@{K}": round(precision_at_k, 2),
            "R_Precision": round(r_precision, 2),
            "Top1_Correct": bool(top1_hit),
            "Random_Baseline": round(random_baseline, 2),
            "Wrong_in_Top_K": ", ".join(f"{c} ({n})" for c, n in confused_with.items()) or "-",
        })

        for _, row in wrong.iterrows():
            shared = top_matching_terms(job_text, text_by_name[row["Candidate"]], top_n=5)
            error_rows.append({
                "Job_Category": category,
                "Wrong_Resume_Category": row["Category"],
                "Resume_ID": row["Candidate"].split("|")[1],
                "Rank": int(ranking.index[ranking["Candidate"] == row["Candidate"]][0]) + 1,
                "Score": row["Matching_Score"],
                "Shared_Terms": ", ".join(term for term, _ in shared),
            })

    return pd.DataFrame(result_rows), pd.DataFrame(error_rows)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("Loading the dataset")
    df = load_and_validate_data(DATA_PATH, required_columns=["ID", "Resume_str", "Category"])
    if df is None:
        logger.error("Evaluation stopped: the dataset could not be loaded.")
        return

    logger.info("Preparing a sample of %d resumes per category", RESUMES_PER_CATEGORY)
    sample = build_sample(df)
    logger.info("Sample size: %d resumes in %d categories", len(sample), sample["Category"].nunique())

    logger.info("Ranking resumes for %d job descriptions", len(JOB_DESCRIPTIONS))
    results, errors = evaluate(sample)
    if results.empty:
        logger.error("No results: none of the tested categories exist in the dataset.")
        return

    results.to_csv(os.path.join(OUTPUT_DIR, "evaluation_results.csv"), index=False)
    errors.to_csv(os.path.join(OUTPUT_DIR, "evaluation_errors.csv"), index=False)

    print("\n===== EVALUATION RESULTS =====")
    print(f"Resumes in the sample: {len(sample)} "
          f"({RESUMES_PER_CATEGORY} per category, {sample['Category'].nunique()} categories)")
    print(results.to_string(index=False))

    print("\n----- Averages -----")
    print(f"Average Precision@{K}:   {results[f'Precision@{K}'].mean():.2f}")
    print(f"Average R-Precision:    {results['R_Precision'].mean():.2f}")
    print(f"Top-1 correct:          {int(results['Top1_Correct'].sum())} of {len(results)}")
    print(f"Average random baseline: {results['Random_Baseline'].mean():.2f}")

    if not errors.empty:
        print("\n===== EXAMPLES OF WRONG RESUMES IN THE TOP RESULTS =====")
        print(errors.head(10).to_string(index=False))

    print(f"\nSaved: {OUTPUT_DIR}/evaluation_results.csv and {OUTPUT_DIR}/evaluation_errors.csv")


if __name__ == "__main__":
    main()
