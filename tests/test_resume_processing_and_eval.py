import pandas as pd
from src.resume_processing import clean_resume_text, transform_resume_text
from src.ai_matcher import calculate_matching_scores, evaluate_ranking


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