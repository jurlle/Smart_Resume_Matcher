# AI Usage Report

**Project:** Smart Resume Matcher – AI-Powered Resume Screening & Job Matching
**Course:** ARTI303 – Programming for Artificial Intelligence | **Group 4**

---

## Summary

| Member | Role | Tool |
|---|---|---|
| Shoug Bandar AlMaymuni | Team Leader | ChatGPT |
| Raghad Saeed Alomari | Data Source & Ethics Lead | Gemini |
| Fatimah Hawas Alshamri | AI & Modeling Engineer | Gemini |
| Batool Ali AlMohammed | Data Processing & Analysis Engineer | ChatGPT |
| Layan Fahad Alwohaibi | User Interface & Documentation Lead | Claude (Anthropic) |

AI tools were used for explanations, code suggestions and reviews. Every member ran and tested the code on their own computer, and only the public Kaggle dataset was shared with the tools.

---

## 1. Shoug Bandar AlMaymuni – Team Leader

**Tool used:** ChatGPT (GPT-6)

**Prompt log:**

| # | What I asked (short summary) | What the AI provided |
|---|---|---|
| 1 | Asked for an explanation of the data exploration steps in the project. | Explained the data exploration process and helped describe the dataset findings in simple English. |
| 2 | Asked for feedback on the final project report. | Reviewed the report and identified incomplete sections, missing information, and areas that needed correction. |
| 3 | Asked for help understanding the project evaluation results. | Helped explain the evaluation metrics, including Precision@10 and R-precision, and their meaning. |

**Verification and corrections:**
- I personally ran `python run_pipeline.py` and checked the output. The dataset contained 2,484 resumes, with 4 columns and no missing values or duplicate rows.
- I checked the processing results and confirmed that 2,482 resumes were processed and the export was successful.
- I reviewed the AI's feedback on the project report. Some incomplete sections and placeholders still needed attention.
- I did not find any incorrect AI-generated results that required correction.

**What I implemented independently:**
- I ran the project pipeline and examined its output.
- I checked the dataset statistics and processing results myself.
- I worked with the evaluation script and its output files.
- I prepared and wrote the project report, and reviewed and completed it based on the project requirements.

---

## 2. Raghad Saeed Alomari – Data Source & Ethics Lead

**Tool used:** Gemini (Google)

**Prompt log:**

| # | What I asked (short summary) | What the AI provided |
|---|---|---|
| 1 | Asked for a review of our project files and required adjustments based on the course guidelines. | Provided a review, noting missing configuration files and un-integrated EDA functions, along with a step-by-step action plan. |
| 2 | Asked how to update our project files to use the new `config.py` file. | Provided code changes for `app.py` and `src/data_processor.py` to import the settings from one place. |
| 3 | Asked whether to remove or keep the EDA functions and how to make them work with Streamlit. | Provided a Streamlit-compatible code snippet for displaying dataset insights and advised keeping the functions for the project requirements. |

**Verification and corrections:**
- Tested data loading locally by running `python src/data_processor.py` to verify that the configuration path worked correctly.
- Added `sys.path.append` to `data_processor.py` to fix the module import path when running scripts from subfolders.

**What I implemented independently:**
- Selected and downloaded the Kaggle dataset.
- Built the Load and Validate code for the CSV dataset with exception handling.
- Wrote the configuration file (`config.py`) and documented the project data.
- Organized the dataset for the project pipeline.
- Updated file imports and path references across the project structure.
- Managed Git version control: staging, committing and pushing the updated project to GitHub.

---

## 3. Fatimah Hawas Alshamri – AI & Modeling Engineer

**Tool used:** Gemini (Google)

**Prompt log:**

| # | What I asked (short summary) | What the AI provided |
|---|---|---|
| 1 | Asked for design help on the project. | Provided suggestions and a structure for designing and organizing the matching, evaluation, and testing parts of the project. |
| 2 | Asked for feedback on my work, tests, and readiness for the project. | Reviewed my test files and progress, confirmed the passing test results and GitHub pushes, and suggested how to present the evaluation evidence. |
| 3 | Shared the `ai_matcher` logic and its tests and asked about them. | Explained how the matching score calculation, ranking evaluation, and top matching terms work and how they are tested in `test_ai_matcher.py`. |

**Verification and corrections:**
- I ran `pytest -v` in my virtual environment and saw all tests pass, then pushed the changes to the main branch (commits d1037da and c3524b3).
- I opened the Streamlit interface and tested uploading sample files. Uploading `.txt` files showed "Please upload at least one resume (PDF)." because the uploader only accepts PDFs.

**What I implemented independently:**
- Wrote, ran and pushed the unit tests to GitHub (main branch, commits d1037da and c3524b3).
- Ran the Streamlit app locally, tested uploading sample resume files, and decided how to use the evaluation evidence and screenshots in the project report.

---

## 4. Batool Ali AlMohammed – Data Processing & Analysis Engineer

**Tool used:** ChatGPT (GPT-6)

**Prompt log:**

| # | What I asked (short summary) | What the AI provided |
|---|---|---|
| 1 | Asked the AI to review and fix my five data processing functions. | Identified code issues and suggested improvements to the existing functions. |
| 2 | Asked for improvements to each of the five functions. | Suggested type hints, comments, input validation, better error handling and logging; pointed out that the stop-word and lemmatizer variables needed to be initialized. |
| 3 | Shared the complete revised module for review. | Reviewed imports, function organization, NLP initialization, and logging. |
| 4 | Asked whether the export function contained mistakes. | Identified an indentation error in the `try` block and provided the corrected version. |
| 5 | Asked how to export the code as a Python file from Google Colab. | Provided methods for saving and downloading the code as a `.py` file. |

**Verification and corrections:**
- Reviewed the indentation of the visualization function and questioned whether the plotting commands were correctly placed inside the function.
- Checked the export function's indentation and received a corrected version after sharing my code.
- Corrected the AI's misunderstanding about the commented NLTK download commands: they were already run in a separate Google Colab cell and were kept as comments as setup instructions for teammates using VS Code.

**What I implemented independently:**
- Worked on the five functions of my data processing role: `clean_resume_text()`, `explore_dataset()`, `visualize_categories()`, `transform_resume_text()` and `export_processed_data()`.
- Used Google Colab to develop and manage my Python code.
- Kept the NLTK download instructions as comments for teammates who use VS Code.
- Organized the functions into `src/resume_processing.py` for integration into the project.

---

## 5. Layan Fahad Alwohaibi – User Interface & Documentation Lead

**Tool used:** Claude (Anthropic)

**Prompt log:**

| # | What I asked (short summary) | What the AI provided |
|---|---|---|
| 1 | Asked for help setting up Python, a virtual environment and Streamlit on my Mac. | Step-by-step commands, including a fix for an SSL certificate error when downloading the NLTK data. |
| 2 | Asked for help building the Streamlit interface based on the team's modules. | A first version of `app.py` (PDF reading, input validation, logging, results table, chart, CSV export), which I then tested and adjusted. |
| 3 | Asked why a Chef resume ranked above a Finance resume in my test. | Helped trace the cause to the stop-word and lemmatizer lines being commented out in `resume_processing.py`. |
| 4 | Asked how to connect the EDA functions and `config.py` to the project. | Suggestions for a "Dataset Insights" tab and a `run_pipeline.py` script that runs the full workflow. |
| 5 | Asked for help writing the README and code documentation. | Drafts of `README.md` and of the docstrings in the modules. |

**Verification and corrections:**
- Tested every version of the app myself with dataset resumes (Finance and Chef) and with invalid input (empty job description, no files).
- Found a wrong ranking myself (a Chef resume above a Finance resume), which revealed the stop-word bug. After the fix, the Chef resumes dropped to the bottom.
- Fixed the resulting `IndentationError` myself.
- Checked a second unexpected ranking by reading both resumes, and added it to the limitations as an example of word matching.
- Took the dataset link and licence from the team (data member and report), not from the AI.

**What I implemented independently:**
- Set up and ran the whole project from scratch and tested the app manually.
- Integrated all modules into the app and fixed the stop-word bug in the processing module.
- Decided the final features of the interface and took the screenshots for the report.
- Uploaded and maintained the files on GitHub and coordinated review notes with the team.

---

## Statement

AI tools were used as described above. All AI-assisted code and text was reviewed, run and tested by the team before it was added to the project.
