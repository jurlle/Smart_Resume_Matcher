"""
Full data processing pipeline for the resume dataset.

Runs every step of the course workflow on data/Resume.csv:
    Load -> Validate -> Explore -> Visualize -> Clean -> Transform -> Export -> Summary

Run with:
    python run_pipeline.py

Outputs:
    - data/processed_resumes.csv         (the cleaned and transformed dataset)
    - outputs/category_distribution.png  (number of resumes per category)
    - outputs/resume_length.png          (distribution of resume length)
"""

import logging
import os

import matplotlib

matplotlib.use("Agg")  # save charts to files instead of opening windows
import matplotlib.pyplot as plt

from config import DATA_PATH, PROCESSED_DATA_PATH
from src.data_processor import load_and_validate_data
from src.resume_processing import (
    clean_resume_text,
    explore_dataset,
    export_processed_data,
    transform_resume_text,
    visualize_categories,
)

OUTPUT_DIR = "outputs"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("pipeline")


def plot_resume_length(df, output_path: str) -> None:
    """Save a histogram of resume length (number of words)."""
    lengths = df["Resume_str"].fillna("").astype(str).str.split().str.len()

    plt.figure(figsize=(10, 5))
    plt.hist(lengths, bins=40, color="#2E86AB", edgecolor="white")
    plt.title("Distribution of Resume Length")
    plt.xlabel("Number of words")
    plt.ylabel("Number of resumes")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1) Load & Validate
    logger.info("Step 1/6 - Load & Validate")
    df = load_and_validate_data(DATA_PATH, required_columns=["ID", "Resume_str", "Category"])
    if df is None:
        logger.error("Pipeline stopped: the dataset could not be loaded.")
        return

    # 2) Explore
    logger.info("Step 2/6 - Explore")
    explore_dataset(df)

    # 3) Visualize
    logger.info("Step 3/6 - Visualize")
    visualize_categories(df)
    plt.savefig(os.path.join(OUTPUT_DIR, "category_distribution.png"), dpi=150)
    plt.close()
    plot_resume_length(df, os.path.join(OUTPUT_DIR, "resume_length.png"))

    # 4) Clean
    logger.info("Step 4/6 - Clean")
    rows_before = len(df)
    df = df.dropna(subset=["Resume_str"]).drop_duplicates(subset=["Resume_str"])
    df["cleaned_text"] = df["Resume_str"].apply(clean_resume_text)

    # 5) Transform (stop-word removal + lemmatization)
    logger.info("Step 5/6 - Transform (this may take a minute)")
    df["processed_text"] = df["cleaned_text"].apply(transform_resume_text)

    # 6) Export
    logger.info("Step 6/6 - Export")
    export_processed_data(
        df[["ID", "Category", "processed_text"]],
        PROCESSED_DATA_PATH,
    )

    # Summary
    words_before = df["Resume_str"].str.split().str.len().mean()
    words_after = df["processed_text"].str.split().str.len().mean()

    print("\n===== PIPELINE SUMMARY =====")
    print(f"Resumes loaded:             {rows_before}")
    print(f"Removed (empty/duplicate):  {rows_before - len(df)}")
    print(f"Resumes processed:          {len(df)}")
    print(f"Categories:                 {df['Category'].nunique()}")
    print(f"Avg words before cleaning:  {words_before:.0f}")
    print(f"Avg words after transform:  {words_after:.0f}")
    print(f"Processed data saved to:    {PROCESSED_DATA_PATH}")
    print(f"Charts saved to:            {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
