
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import html
import os
import nltk

# Resume cleaning function

def clean_resume_text(text):

    # Handle missing or invalid text
    if not isinstance(text, str):
        return ""

    # Decode HTML entities
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    return text.strip()
    pass

# Explore dataset funcion

def explore_dataset(df):
    print("===== DATASET OVERVIEW =====")
    print("Shape:", df.shape)

    print("\n===== COLUMN INFORMATION =====")
    print(df.info())

    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum())

    print("\n===== DUPLICATE ROWS =====")
    print("Duplicate rows:", df.duplicated().sum())

    print("\n===== DUPLICATE RESUMES =====")
    print("Duplicate resume texts:",
          df["Resume_str"].duplicated().sum())

    print("\n===== CATEGORY DISTRIBUTION =====")
    print(df["Category"].value_counts())

    print("\n===== RESUME LENGTH STATISTICS =====")
    resume_lengths = df["Resume_str"].str.len()
    print(resume_lengths.describe())

    return df
  

# Visualize categories

def visualize_categories(df):
    category_counts = df["Category"].value_counts()

    plt.figure(figsize=(12, 7))

    sns.countplot(
        data=df,
        y="Category",
        order=category_counts.index,
        hue="Category",
        palette="viridis",
        legend=False
)

plt.title("Number of Resumes per Category")
plt.xlabel("Number of Resumes")
plt.ylabel("Resume Category")
plt.tight_layout()
plt.show()


# The Transformation Function

def transform_resume_text(text):

    if not isinstance(text, str):
        return ""

    # Preserve important technical terms during tokenization
    tokens = re.findall(
        r"\.net|c\+\+|c#|node\.js|ci/cd|[a-z]+(?:'[a-z]+)?|\d+",
        text.lower()
    )

    # Remove stop words
    filtered_tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    # Apply lemmatization
    lemmatized_tokens = [
        lemmatizer.lemmatize(word)
        for word in filtered_tokens
    ]

    return " ".join(lemmatized_tokens)


# Export function

import os

def export_processed_data(df, output_path="data/processed_resumes.csv"):
    try:
        # Create the output folder if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Export the processed dataset
        df.to_csv(output_path, index=False, encoding="utf-8")

        print(f"Dataset successfully exported to: {output_path}")

    except Exception as e:
        print(f"Error exporting dataset: {e}")
