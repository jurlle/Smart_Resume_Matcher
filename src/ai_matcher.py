"""
AI matching module.

Ranks resumes against a job description using TF-IDF and Cosine Similarity:
    - TF-IDF turns each text into a vector of numbers. A word gets a high
      weight when it is frequent in one document but rare in the others.
    - Cosine Similarity measures how close two vectors are
      (0 = nothing in common, 1 = identical). We multiply it by 100
      to get a matching score in percent.

Functions:
    calculate_matching_scores : rank resumes for one job description
    evaluate_ranking          : measure ranking quality with precision@k
    top_matching_terms        : explain a score with the most important shared words
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd


def calculate_matching_scores(job_description: str, resumes_data: list[dict]) -> pd.DataFrame:
    """Rank resumes by how well they match a job description.

    Args:
        job_description: the (cleaned) job description text.
        resumes_data: list of dictionaries, one per resume, with the keys
            "candidate_name" and "cleaned_text".

    Returns:
        A DataFrame with the columns "Candidate" and "Matching_Score"
        (0-100), sorted from the best match to the worst. An empty
        DataFrame is returned if the job description or the resumes are missing.
    """
    if not job_description or not resumes_data:
        return pd.DataFrame(columns=["Candidate", "Matching_Score"])

    # The job description is document 0, the resumes are documents 1..n
    documents = [job_description] + [res["cleaned_text"] for res in resumes_data]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)

    # Similarity between the job description and every resume
    similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    results = []
    for idx, res in enumerate(resumes_data):
        score_percentage = round(float(similarity_scores[idx]) * 100, 2)
        results.append({
            "Candidate": res["candidate_name"],
            "Matching_Score": score_percentage,
        })

    return (
        pd.DataFrame(results)
        .sort_values(by="Matching_Score", ascending=False)
        .reset_index(drop=True)
    )


def evaluate_ranking(job_description: str, resumes_data: list[dict], expected_top_candidates: list[str]) -> dict:
    """Measure how good the ranking is, using precision@k.

    k is the number of expected candidates. precision@k is the share of
    the top k ranked resumes that are in the expected list
    (1.0 = all of them are correct, 0.0 = none of them).

    Args:
        job_description: the (cleaned) job description text.
        resumes_data: list of {"candidate_name", "cleaned_text"} dictionaries.
        expected_top_candidates: names of the candidates that should rank at the top.

    Returns:
        A dictionary with:
            "ranked_candidates": list of (name, score in %) from best to worst
            "precision_at_<k>": the precision value
    """
    documents = [job_description] + [res["cleaned_text"] for res in resumes_data]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)

    scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    ranked = sorted(
        zip([r["candidate_name"] for r in resumes_data], scores),
        key=lambda x: x[1],
        reverse=True,
    )

    k = len(expected_top_candidates)
    predicted_top_k = [name for name, _ in ranked[:k]]
    relevant_in_top_k = sum(1 for name in predicted_top_k if name in expected_top_candidates)
    precision_at_k = round(relevant_in_top_k / k, 2) if k > 0 else 0.0

    return {
        "ranked_candidates": [(name, round(float(s) * 100, 2)) for name, s in ranked],
        f"precision_at_{k}": precision_at_k,
    }


def top_matching_terms(job_description: str, resume_text: str, top_n: int = 10) -> list[tuple[str, float]]:
    """Find the shared words that added most to a resume's score.

    For every word, the TF-IDF weight in the job description is multiplied
    by its weight in the resume. A word gets a high value only if it is
    important in both texts. These words explain the matching score to the recruiter.

    Args:
        job_description: the (cleaned) job description text.
        resume_text: the (cleaned) resume text.
        top_n: the maximum number of words to return.

    Returns:
        A list of (word, value) pairs from the most to the least important.
        Words that do not appear in both texts are not included.
    """
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([job_description, resume_text])
    feature_names = vectorizer.get_feature_names_out()

    job_vec = tfidf_matrix[0].toarray().flatten()
    res_vec = tfidf_matrix[1].toarray().flatten()
    combined_scores = job_vec * res_vec  # zero if the word is missing in one of the texts

    top_indices = combined_scores.argsort()[::-1][:top_n]
    return [
        (feature_names[i], round(float(combined_scores[i]), 4))
        for i in top_indices
        if combined_scores[i] > 0
    ]
