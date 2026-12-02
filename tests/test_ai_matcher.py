from src.ai_matcher import calculate_matching_scores, evaluate_ranking, top_matching_terms


def test_matching_order_and_scores():
    job_desc = "python machine learning nlp scikit learn data analysis"
    resumes = [
        {"candidate_name": "Candidate A", "cleaned_text": "python machine learning scikit learn nlp"},
        {"candidate_name": "Candidate B", "cleaned_text": "accounting payroll tax auditing excel"},
    ]

    df = calculate_matching_scores(job_desc, resumes)

    assert not df.empty
    assert df.iloc[0]["Candidate"] == "Candidate A"
    assert df.iloc[0]["Matching_Score"] > df.iloc[1]["Matching_Score"]


def test_empty_inputs():
    df = calculate_matching_scores("", [])
    assert df.empty


def test_evaluate_ranking_and_top_terms():
    job_desc = "python nlp machine learning"
    resumes = [
        {"candidate_name": "Top 1", "cleaned_text": "python nlp machine learning"},
        {"candidate_name": "Low", "cleaned_text": "hr recruitment payroll"},
    ]

    eval_res = evaluate_ranking(job_desc, resumes, ["Top 1"])
    assert eval_res["precision_at_1"] == 1.0

    terms = top_matching_terms(job_desc, resumes[0]["cleaned_text"], top_n=3)
    assert len(terms) > 0