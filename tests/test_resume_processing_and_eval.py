import pandas as pd
from src.resume_processing import clean_resume_text, transform_resume_text
from src.ai_matcher import calculate_matching_scores, evaluate_ranking


def test_clean_resume_text_basic_and_empty():
    cleaned = clean_resume_text("  Python,   SQL!! & Machine Learning...  ")
    assert isinstance(cleaned, str)
    assert len(cleaned) > 0
    assert clean_resume_text("") == ""
    assert clean_resume_text(None) == ""


def test_transform_resume_text():
    df = pd.DataFrame({
        "ID": [101, 102],
        "Category": ["DATA-SCIENCE", "HR"],
        "Resume_str": [
            "Experienced Python developer with SQL and machine learning.",
            "HR specialist handling payroll, recruitment, and onboarding.",
        ],
    })
    transformed = transform_resume_text(df)
    assert transformed is not None


def test_matching_and_evaluation_integration():
    resumes = [
        {
            "candidate_name": "DATA-SCIENCE_101",
            "cleaned_text": clean_resume_text("Python SQL machine learning data analysis"),
        },
        {
            "candidate_name": "HR_102",
            "cleaned_text": clean_resume_text("HR payroll recruitment onboarding"),
        },
    ]
    jd = clean_resume_text("Python machine learning SQL")
    scores = calculate_matching_scores(jd, resumes)

    assert not scores.empty
    assert scores.iloc[0]["Candidate"] == "DATA-SCIENCE_101"

    eval_result = evaluate_ranking(jd, resumes, ["DATA-SCIENCE_101"])
    assert eval_result is not None