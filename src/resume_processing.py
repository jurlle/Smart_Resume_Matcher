import nltk
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
import logging
import re
import html

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# run this once in your environment:

#     nltk.download("stopwords")
#     nltk.download("wordnet")

# initialize the NLP tools:

#     stop_words = set(stopwords.words("english"))
#     lemmatizer = WordNetLemmatizer()

# configuring module logger
logger = logging.getLogger(__name__)

# 1) resume cleaning function

def clean_resume_text(text: str) -> str:

    # Handle missing or invalid values
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

# 2) Explore the dataset

def explore_dataset(df: pd.DataFrame) -> pd.DataFrame:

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

# 3) Visualize function

def visualize_categories(df: pd.DataFrame) -> None:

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

#4) Transform function

def transform_resume_text(text: str) -> str:

    # Handle missing or invalid text
    if not isinstance(text, str):
        return ""

    tokens = re.findall(r"\.net|c\+\+|c#|node\.js|ci/cd|[a-z]+(?:'[a-z]+)?|\d+",text.lower())
    filtered_tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    lemmatized_tokens = [
        lemmatizer.lemmatize(word)
        for word in filtered_tokens
    ]

    return " ".join(lemmatized_tokens)

# 5) Export function

def export_processed_data(
df: pd.DataFrame,
output_path: str = "data/processed_resumes.csv"
) -> str:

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