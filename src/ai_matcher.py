from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd


def calculate_matching_scores(job_description: str, resumes_data: list[dict]) -> pd.DataFrame:
    if not job_description or not resumes_data:
        return pd.DataFrame(columns=["Candidate", "Matching_Score"])

    documents = [job_description] + [res["cleaned_text"] for res in resumes_data]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)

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
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([job_description, resume_text])
    feature_names = vectorizer.get_feature_names_out()

    job_vec = tfidf_matrix[0].toarray().flatten()
    res_vec = tfidf_matrix[1].toarray().flatten()
    combined_scores = job_vec * res_vec

    top_indices = combined_scores.argsort()[::-1][:top_n]
    return [
        (feature_names[i], round(float(combined_scores[i]), 4))
        for i in top_indices
        if combined_scores[i] > 0
    ]