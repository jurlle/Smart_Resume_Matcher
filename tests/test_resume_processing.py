from src.resume_processing import clean_resume_text, transform_resume_text
from src.ai_matcher import calculate_matching_scores, evaluate_ranking


def test_clean_resume_text_basic_and_empty():
    cleaned = clean_resume_text("  Python,   SQL!! & Machine Learning...  ")
    assert cleaned == "python, sql!! & machine learning..."
    assert clean_resume_text("") == ""
    assert clean_resume_text(None) == ""


def test_clean_resume_text_removes_urls_tags_and_html_entities():
    text = "Visit https://example.com <b>Python</b> &amp; SQL"
    assert clean_resume_text(text) == "visit python & sql"


def test_transform_resume_text_removes_stopwords_and_lemmatizes():
    result = transform_resume_text("The developers are working with C++ and .NET")
    tokens = result.split()

    assert "the" not in tokens          # stop word removed
    assert "and" not in tokens          # stop word removed
    assert "developer" in tokens        # lemmatized from "developers"
    assert "c++" in tokens              # technical term kept as one token
    assert ".net" in tokens


def test_transform_resume_text_invalid_input():
    assert transform_resume_text(None) == ""
    assert transform_resume_text(123) == ""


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
    assert scores.iloc[0]["Matching_Score"] > scores.iloc[1]["Matching_Score"]

    eval_result = evaluate_ranking(jd, resumes, ["DATA-SCIENCE_101"])
    assert eval_result["precision_at_1"] == 1.0