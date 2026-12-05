# 📄 Smart Resume Matcher

**AI-Powered Smart Resume Screening & Job Matching System**
ARTI303 – Programming for Artificial Intelligence | Final Project

---

## Overview

Recruiters spend hours reading resumes one by one and comparing them with a job's requirements.
**Smart Resume Matcher** is a Python application that does this first screening automatically:

1. The recruiter pastes a **job description**.
2. The recruiter uploads one or more **resumes (PDF)**.
3. The system extracts the text, cleans it, and uses **NLP (TF-IDF + Cosine Similarity)** to give each candidate a **matching score**.
4. The candidates are ranked, shown in a table and a chart, and the results can be **exported to CSV**.

**Target users:** HR departments and recruiters.
**Domain:** Human Resources / Document Processing.

> The score is a decision-support tool, not a final hiring decision. Recruiters should always review the resumes themselves.

---

## Features

- Upload multiple PDF resumes at once
- Input validation (empty job description, missing files, non-PDF, oversized or unreadable files)
- Text cleaning, stop-word removal and lemmatization
- AI ranking with TF-IDF and Cosine Similarity
- Results table, ranking chart, and the top shared keywords for each candidate ("Why this score?")
- Export of results to CSV
- Logging of all events to `logs/app.log`
- **Dataset Insights** tab: statistics and charts of the Kaggle dataset

---

## Project Structure

```
Smart_Resume_Matcher/
├── app.py                    # Streamlit interface – entry point of the project
├── config.py                 # Project settings (paths and limits)
├── config_example.py         # Example configuration with comments
├── run_pipeline.py           # Full data workflow on the dataset (Load → Summary)
├── evaluate.py               # Evaluation of the matching model on the dataset
├── requirements.txt          # Python libraries needed
├── README.md                 # This file
├── src/
│   ├── data_processor.py     # Load & validate the dataset
│   ├── resume_processing.py  # Clean, explore, visualize, transform & export
│   └── ai_matcher.py         # AI matching, evaluation and top matching terms
├── tests/
│   ├── test_ai_matcher.py          # Unit tests for the AI module
│   └── test_resume_processing.py   # Tests for cleaning, transformation and matching
├── data/
│   ├── Resume.csv            # Resume dataset (text + category)
│   ├── resume_data/          # Dataset resumes as PDF files, one folder per category
│   └── samples/              # 8 test resumes + 4 test job descriptions
└── outputs/                  # Charts and evaluation results
```

---

## Dataset

- **Name:** Resume Dataset (Kaggle)
- **Link:** https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
- **Content:** 2,484 resumes in 24 job categories (e.g. Finance, HR, IT, Chef), available as text (`Resume.csv`) and as PDF files.
- **Original source:** resume examples collected from livecareer.com.
- **Author:** Snehaan Bhawal (2021)
- **License:** [CC0 1.0 Universal (Public Domain)](https://creativecommons.org/publicdomain/zero/1.0/). The resumes were originally collected from livecareer.com, so we use them for educational purposes only.
- **Limitations:** the resumes are written in English only, and they are public resume examples, not real applications.

---

## Installation

> Requires **Python 3.10 or newer**.

**1. Download the project**

```bash
git clone https://github.com/jurlle/Smart_Resume_Matcher.git
cd Smart_Resume_Matcher
```
(Or download the ZIP from GitHub and open the folder.)

**2. Create and activate a virtual environment**

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```

You should see `(.venv)` at the start of the terminal line.

**3. Install the libraries**

```bash
pip install -r requirements.txt
```

**4. Download the NLTK language data (one time only)**

```bash
python -m nltk.downloader stopwords wordnet
```

> **macOS note:** if this step shows `CERTIFICATE_VERIFY_FAILED`, run this instead:
> ```bash
> SSL_CERT_FILE=$(python3 -m certifi) python3 -m nltk.downloader stopwords wordnet
> ```

---

## Configuration

All project settings are kept in one place, `config.py`, so they can be changed without editing the code. `config_example.py` is a commented copy to use as a reference when setting up the project on another computer:

| Setting | Default | Meaning |
|---|---|---|
| `DATA_PATH` | `data/Resume.csv` | Path of the resume dataset |
| `RESUME_DIR` | `data/resume_data` | Folder of the sample PDF resumes |
| `PROCESSED_DATA_PATH` | `data/processed_resumes.csv` | Where the processed dataset is exported |
| `MAX_FILE_SIZE_MB` | `5` | Largest resume file the app accepts (MB) |
| `MIN_JOB_DESCRIPTION_WORDS` | `5` | Shortest job description the app accepts (words) |

---

## Data Processing Pipeline

`run_pipeline.py` runs the full course workflow on the whole dataset:

**Load → Validate → Explore → Visualize → Clean → Transform → Export → Summary**

```bash
python run_pipeline.py
```

It prints the exploration statistics and a summary, and creates:

- `data/processed_resumes.csv` – the cleaned and transformed resumes
- `outputs/category_distribution.png` – number of resumes per category
- `outputs/resume_length.png` – distribution of resume length

---

## How to Run the App

```bash
streamlit run app.py
```

The app opens in your browser (usually at `http://localhost:8501`). It has two tabs:

- **🎯 Match Resumes** – rank uploaded resumes against a job description
- **📊 Dataset Insights** – explore the Kaggle dataset (categories, resume length, missing values, duplicates)

### Example

The folder `data/samples/` has 8 test resumes and the file `sample_job_descriptions.txt` with 4 job descriptions and the expected result of each one.

1. Open `data/samples/sample_job_descriptions.txt` and copy one job description (for example **Data Scientist**).
2. Paste it in the app and upload all 8 PDF files from `data/samples/`.
3. Click **Analyze & Match**.

**Expected results:**

| Job description | Expected top candidate(s) |
|---|---|
| Data Scientist | Sara, then Lina |
| HR Specialist | Noura |
| Backend Software Developer | Faisal |
| Data Analyst | Huda, then Sara |

You can also test with the dataset resumes: paste a finance job description and upload resumes from `data/resume_data/FINANCE/` and `data/resume_data/CHEF/` – the Finance resumes should rank at the top.

### Invalid input examples

| Input | Expected behavior |
|---|---|
| Empty job description | Error: "Please enter a job description." |
| Job description shorter than 5 words | Error asking for a longer description |
| No files uploaded | Error: "Please upload at least one resume (PDF)." |
| Scanned / damaged PDF | The file is skipped with a warning; the other files are still analyzed |

---

## Running the Tests

From the project folder:

```bash
python -m pytest
```

---

## Evaluation

The dataset has no human scores for "resume X fits job Y", so the resume **Category** is used as an indirect ground truth. `evaluate.py` writes one job description for each of 8 categories, ranks a fixed random sample of 480 resumes (20 per category) and checks how many of the top results come from the right category.

```bash
python evaluate.py
```

| Metric | Result | Random ranking |
|---|---|---|
| Average Precision@10 | **0.68** | 0.04 |
| Average R-Precision | **0.56** | 0.04 |
| Top-1 resume from the correct category | **5 of 8** | – |

The full results are saved in `outputs/evaluation_results.csv`, and the wrong resumes found in the top 10 (with the words they share with the job description) in `outputs/evaluation_errors.csv`.

---

## How the AI Works

1. **TF-IDF** turns each text into numbers: words that are frequent in one document but rare across all documents get a higher weight.
2. **Cosine Similarity** measures how close the resume's vector is to the job description's vector (0% = nothing in common, 100% = identical).
3. Candidates are ranked by this score.

---

## Limitations

- The model matches **words, not meaning**: "spreadsheets" and "Excel" are treated as different words.
- Scores are relative and usually low (often under 30%) because resumes contain many words that are not in the job description.
- Titles can be misleading: a resume titled "Finance Manager" with mostly IT content can score lower than a chef's resume that mentions accounting experience.
- English only; scanned (image) PDFs cannot be read.

---

## Team

| Member | Role |
|---|---|
| Shoug Bandar AlMaymuni | Team Leader – problem definition, existing solutions, project report |
| Raghad Saeed Alomari | Data Source & Ethics Lead – dataset, load & validate, configuration |
| Batool Ali AlMohammed | Data Processing & Analysis Engineer – clean, explore, visualize, transform & export |
| Fatimah Hawas Alshamri | AI & Modeling Engineer – TF-IDF matching model, evaluation, tests |
| Layan Fahad Alwohaibi | User Interface & Documentation Lead – Streamlit app, integration, logging, AI usage report, presentation |

**Group 4** – ARTI303