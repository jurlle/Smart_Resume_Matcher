"""
Resume text processing module.

Covers the data workflow steps after loading:
    1) Clean      - clean_resume_text()
    2) Explore    - explore_dataset()
    3) Visualize  - visualize_categories()
    4) Transform  - transform_resume_text()  (stop-word removal + lemmatization)
    5) Export     - export_processed_data()

Before the first run, download the NLTK language data once:
    python -m nltk.downloader stopwords wordnet
"""

import html
import logging
import os
import re

import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Initialize the NLP tools (created once, used by transform_resume_text)
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Module logger
logger = logging.getLogger(__name__)


# 1) Clean

def clean_resume_text(text: str) -> str:
    """Clean raw resume text.

    Steps: decode HTML characters (e.g. "&amp;" -> "&"), convert to
    lowercase, remove URLs and HTML tags, and replace extra spaces and
    new lines with a single space.

    Args:
        text: the raw resume or job description text.

    Returns:
        The cleaned text, or an empty string if the input is missing or not text.
    """
    # Handle missing or invalid values
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# 2) Explore

def explore_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Print an overview of the resume dataset.

    Shows the shape, column types, missing values, duplicate rows,
    duplicate resume texts, the number of resumes per category and
    statistics of resume length (in characters).

    Args:
        df: the dataset with at least the columns "Resume_str" and "Category".

    Returns:
        The same DataFrame (unchanged), so the function can be used in a pipeline.

    Raises:
        TypeError: if df is not a DataFrame.
        ValueError: if df is empty or the required columns are missing.
    """
    # Validate the input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The dataset is empty.")

    # Check required columns
    required_columns = ["Resume_str", "Category"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("===== DATASET OVERVIEW =====")
    print("Shape:", df.shape)
    print("\n===== COLUMN INFORMATION =====")
    df.info()
    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum())
    print("\n===== DUPLICATE ROWS =====")
    print("Duplicate rows:", df.duplicated().sum())
    print("\n===== DUPLICATE RESUMES =====")
    print("Duplicate resume texts:", df["Resume_str"].duplicated().sum())
    print("\n===== CATEGORY DISTRIBUTION =====")
    print(df["Category"].value_counts())
    print("\n===== RESUME LENGTH STATISTICS =====")
    resume_lengths = df["Resume_str"].fillna("").astype(str).str.len()
    print(resume_lengths.describe())

    return df


# 3) Visualize

def visualize_categories(df: pd.DataFrame) -> None:
    """Draw a horizontal bar chart of the number of resumes per category.

    The chart is drawn on the current matplotlib figure. In a script it is
    shown with plt.show(); the Streamlit app and run_pipeline.py display or
    save it with plt.gcf() / plt.savefig().

    Args:
        df: the dataset with a "Category" column.

    Raises:
        TypeError: if df is not a DataFrame.
        ValueError: if df is empty or has no "Category" column.
    """
    # Validate the input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The dataset is empty.")

    if "Category" not in df.columns:
        raise ValueError("The dataset must contain a 'Category' column.")

    category_counts = df["Category"].value_counts()

    plt.figure(figsize=(12, 7))
    sns.barplot(
        x=category_counts.values,
        y=category_counts.index,
        hue=category_counts.index,
        palette="viridis",
        legend=False
    )

    plt.title("Number of Resumes per Category", fontsize=14)
    plt.xlabel("Number of Resumes")
    plt.ylabel("Resume Category")

    plt.tight_layout()
    plt.show()


# 4) Transform

def transform_resume_text(text: str) -> str:
    """Prepare cleaned text for the AI model.

    Steps:
        1. Tokenization: split the text into words. Technical terms such as
           ".net", "c++", "c#", "node.js" and "ci/cd" are kept as one token.
        2. Stop-word removal: remove common English words (e.g. "the", "and").
        3. Lemmatization: change each word to its basic form
           (e.g. "developers" -> "developer").

    Args:
        text: the cleaned text.

    Returns:
        The processed words joined by spaces, or an empty string if the
        input is missing or not text.
    """
    # Handle missing or invalid text
    if not isinstance(text, str):
        return ""

    tokens = re.findall(r"\.net|c\+\+|c#|node\.js|ci/cd|[a-z]+(?:'[a-z]+)?|\d+", text.lower())
    filtered_tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    lemmatized_tokens = [
        lemmatizer.lemmatize(word)
        for word in filtered_tokens
    ]

    return " ".join(lemmatized_tokens)


# 5) Export

def export_processed_data(
    df: pd.DataFrame,
    output_path: str = "data/processed_resumes.csv"
) -> str:
    """Save the processed dataset to a CSV file.

    The output folder is created if it does not exist.

    Args:
        df: the processed dataset.
        output_path: where to save the CSV file.

    Returns:
        The path of the saved file.

    Raises:
        TypeError: if df is not a DataFrame.
        Exception: any error while writing the file is logged and raised again.
    """
    # Validate the input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    try:
        output_dir = os.path.dirname(output_path)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        df.to_csv(
            output_path,
            index=False,
            encoding="utf-8"
        )

        logger.info(
            f"Processed dataset successfully exported to: {output_path}"
        )

        return output_path

    except Exception:
        logger.exception("Failed to export the processed dataset.")
        raise
