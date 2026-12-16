# Job Candidate Matching and Ranking System

## 1. Project Overview

This project implements an intelligent job candidate matching system that evaluates the relevance of candidate resumes against job descriptions.

The system combines text retrieval, semantic similarity, skill extraction, ranking fusion and machine-learning classification to support candidate ranking.

The objective is to compare different matching approaches and investigate whether combining semantic similarity with explicit skill matching improves candidate ranking.

## 2. System Architecture

The project is organised into eight components:

| Component | Description |
|---|---|
| C1 | Dataset generation, preprocessing and data splitting |
| C2 | TF-IDF and Word2Vec text representations |
| C3 | Skill extraction, normalisation and skill matching |
| C4 | Ranking fusion and ranking evaluation |
| C5 | Support Vector Machine classification |
| C6 | Feed-forward neural network classification |
| C7 | Feedback sentiment analysis |
| C8 | Integrated candidate ranking pipeline |

### Main ranking approach

The integrated ranking pipeline combines semantic similarity and skill matching.

The current fusion configuration is:

\[
S_{\text{final}}=0.70S_{\text{semantic}}+0.30S_{\text{skill}}
\]

The final ranking score is used to order candidates for a given job description.

TF-IDF and Word2Vec are evaluated as alternative semantic representations.

## 3. Project Structure

```text
job_candidate_matching/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── splits/
│   └── evaluation/
├── outputs/
│   ├── c1/
│   ├── c4/
│   ├── c5/
│   ├── c6/
│   ├── c7/
│   └── c8/
├── src/
│   ├── c1/
│   ├── c2/
│   ├── c3/
│   ├── c4/
│   ├── c5/
│   ├── c6/
│   ├── c7/
│   └── c8/
├── notebooks/
├── reports/
├── README.md
├── requirements.txt
└── decision_log.md
```

## 4. Technologies

- Python
- NumPy and Pandas
- scikit-learn
- Gensim Word2Vec
- NLTK
- SciPy
- Matplotlib and Seaborn
- Joblib
- RapidFuzz

## 5. Installation

Python 3.11 is the development environment used for this project.

Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Download the NLTK resources required by the preprocessing pipeline:

```bash
python -m nltk.downloader stopwords wordnet omw-1.4
```

## 6. Running the Project

Run commands from the project root directory.

The integrated candidate ranking pipeline can be executed using:

```bash
python -m src.c8.rank \
  --jd-file data/raw/custom_jd.txt \
  --top-k 10
```

The pipeline generates candidate ranking results in:

```text
outputs/c8/ranking_results.csv
```

Other component scripts are available under their respective directories in `src/`. Refer to each script's command-line arguments before execution.

## 7. Evaluation

The project evaluates ranking configurations using:

- Spearman rank correlation
- Normalized Discounted Cumulative Gain (NDCG)
- Precision at K
- Classification accuracy
- Precision, recall and F1-score
- Confusion matrices

The four evaluated ranking configurations are:

1. TF-IDF only
2. Word2Vec only
3. TF-IDF + skill matching
4. Word2Vec + skill matching

The exploratory evaluation using 54 provisionally reviewed candidate-job pairs produced the following average Spearman correlations:

| Configuration | Spearman |
|---|---:|
| TF-IDF only | 0.6332 |
| TF-IDF + Skills | 0.7068 |
| Word2Vec only | 0.7183 |
| Word2Vec + Skills | 0.7580 |

Word2Vec + Skills achieved the highest average Spearman correlation in this evaluation.

These results are preliminary. The relevance judgments were based on processed resume information and were not independently verified against original resumes.

## 8. Important Limitations

- The manually reviewed evaluation contains a limited sample of 54 candidate-job pairs.
- The relevance judgments are provisional and should not be treated as independently verified ground truth.
- The classification models were trained using proxy labels derived from job-family matching.
- Classification performance against proxy labels does not establish real-world recruitment suitability.
- Further evaluation using independently annotated resumes and job descriptions is required.

## 9. Reproducibility

The project includes processed datasets, train-validation-test splits, model outputs, evaluation results and visualisations under the `data/` and `outputs/` directories.

Some outputs depend on the trained model artifacts and datasets included in the submission. Run the pipeline from the project root directory.
