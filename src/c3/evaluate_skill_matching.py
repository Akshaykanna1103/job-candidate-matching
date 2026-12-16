
import json
import re
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from .skill_lexicon import normalize_skill


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT_DIR / "outputs/c3/skill_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FUZZY_THRESHOLD = 85
JACCARD_THRESHOLD = 0.50

RANDOM_SEED = 42


# --------------------------------------------------
# 2. MANUALLY LABELLED SKILL PAIRS
# --------------------------------------------------

# Label 1 = semantically equivalent skills.
# Label 0 = different skills.
#
# These are manually curated examples, not model-generated labels.

POSITIVE_PAIRS = [

    ("Python", "python3"),
    ("JavaScript", "JS"),
    ("TypeScript", "TS"),
    ("Machine Learning", "ML"),
    ("Deep Learning", "DL"),
    ("Artificial Intelligence", "AI"),
    ("Natural Language Processing", "NLP"),
    ("Computer Vision", "CV"),
    ("Scikit-learn", "sklearn"),
    ("TensorFlow", "TF"),
    ("PyTorch", "torch"),
    ("OpenCV", "open cv"),
    ("PostgreSQL", "postgres"),
    ("MySQL", "my sql"),
    ("MongoDB", "mongo db"),
    ("Microsoft Excel", "Excel"),
    ("Power BI", "PowerBI"),
    ("Data Visualisation", "Data Visualization"),
    ("Data Analytics", "Data Analysis"),
    ("HTML5", "HTML"),
    ("CSS3", "CSS"),
    ("ReactJS", "React"),
    ("React.js", "React"),
    ("AngularJS", "Angular"),
    ("VueJS", "Vue.js"),
    ("NodeJS", "Node.js"),
    ("ExpressJS", "Express.js"),
    ("NextJS", "Next.js"),
    ("Fast API", "FastAPI"),
    ("RESTful API", "REST API"),
    ("Graph QL", "GraphQL"),
    ("SpringBoot", "Spring Boot"),
    ("Amazon Web Services", "AWS"),
    ("Microsoft Azure", "Azure"),
    ("Google Cloud", "Google Cloud Platform"),
    ("K8s", "Kubernetes"),
    ("Apache Spark", "Spark"),
    ("PySpark", "Py Spark"),
    ("Apache Kafka", "Kafka"),
    ("Apache Hadoop", "Hadoop"),
    ("Large Language Model", "LLM"),
    ("Large Language Models", "LLMs"),
    ("Retrieval-Augmented Generation", "RAG"),
    ("Vector Database", "Vector DB"),
    ("Object-Oriented Programming", "OOP"),
    ("Data Structures and Algorithms", "DSA"),
    ("Software Engineering", "Software Development"),
    ("Statistical Analysis", "Statistics"),
    ("Core Java", "Java"),
    ("Microsoft Excel", "MS Excel"),
]


NEGATIVE_PAIRS = [

    ("Python", "Java"),
    ("JavaScript", "Java"),
    ("TypeScript", "JavaScript"),
    ("Machine Learning", "Deep Learning"),
    ("Artificial Intelligence", "Machine Learning"),
    ("Natural Language Processing", "Computer Vision"),
    ("Computer Vision", "Neural Networks"),
    ("Scikit-learn", "TensorFlow"),
    ("TensorFlow", "PyTorch"),
    ("PostgreSQL", "MySQL"),
    ("MySQL", "MongoDB"),
    ("SQL", "NoSQL"),
    ("Excel", "Tableau"),
    ("Power BI", "Tableau"),
    ("Data Science", "Data Engineering"),
    ("Data Analysis", "Data Visualization"),
    ("HTML", "CSS"),
    ("React", "Angular"),
    ("React", "Vue.js"),
    ("Node.js", "Django"),
    ("Express.js", "FastAPI"),
    ("REST API", "GraphQL"),
    ("Spring Boot", "Django"),
    ("Flask", "Django"),
    ("AWS", "Azure"),
    ("Azure", "Google Cloud Platform"),
    ("Docker", "Kubernetes"),
    ("Jenkins", "Docker"),
    ("Git", "GitHub"),
    ("Linux", "Windows"),
    ("Apache Spark", "Apache Kafka"),
    ("Hadoop", "Spark"),
    ("Kafka", "RabbitMQ"),
    ("LLM", "NLP"),
    ("RAG", "Fine Tuning"),
    ("LangChain", "LlamaIndex"),
    ("FAISS", "Pinecone"),
    ("Vector Database", "Relational Database"),
    ("OOP", "Functional Programming"),
    ("DSA", "Database Management"),
    ("Agile", "Scrum"),
    ("Statistics", "Probability"),
    ("C++", "C#"),
    ("Ruby", "Python"),
    ("PHP", "Java"),
    ("Swift", "Kotlin"),
    ("Redis", "MongoDB"),
    ("Oracle Database", "PostgreSQL"),
    ("Machine Learning", "Data Analysis"),
    ("Neural Networks", "Decision Trees"),
]


# --------------------------------------------------
# 3. BUILD THE LABELLED DATASET
# --------------------------------------------------

def build_labelled_dataset():

    rows = []

    for jd_skill, cv_skill in POSITIVE_PAIRS:

        rows.append({
            "jd_skill": jd_skill,
            "cv_skill": cv_skill,
            "label": 1,
        })

    for jd_skill, cv_skill in NEGATIVE_PAIRS:

        rows.append({
            "jd_skill": jd_skill,
            "cv_skill": cv_skill,
            "label": 0,
        })

    df = pd.DataFrame(rows)

    if len(df) < 100:
        raise ValueError(
            f"Expected at least 100 pairs, found {len(df)}"
        )

    if df.duplicated(
        subset=["jd_skill", "cv_skill"]
    ).any():
        raise ValueError("Duplicate skill pairs detected.")

    if df["label"].nunique() != 2:
        raise ValueError("Both positive and negative labels required.")

    if df["label"].value_counts().min() < 30:
        raise ValueError(
            "Insufficient examples in one of the classes."
        )

    return df


# --------------------------------------------------
# 4. METHOD 1: EXACT CANONICAL MATCHING
# --------------------------------------------------

def exact_canonical_matching(skill_a, skill_b):

    normalized_a = normalize_skill(skill_a)
    normalized_b = normalize_skill(skill_b)

    return int(
        normalized_a is not None
        and normalized_b is not None
        and normalized_a == normalized_b
    )


# --------------------------------------------------
# 5. METHOD 2: JACCARD STRING SIMILARITY
# --------------------------------------------------

def tokenize_skill(skill):

    return set(
        re.findall(r"[a-z0-9+#.]+", skill.lower())
    )


def jaccard_similarity(skill_a, skill_b):

    tokens_a = tokenize_skill(skill_a)
    tokens_b = tokenize_skill(skill_b)

    if not tokens_a or not tokens_b:
        return 0.0

    intersection = tokens_a.intersection(tokens_b)
    union = tokens_a.union(tokens_b)

    return len(intersection) / len(union)


def jaccard_matching(skill_a, skill_b):

    score = jaccard_similarity(skill_a, skill_b)

    return int(score >= JACCARD_THRESHOLD), score


# --------------------------------------------------
# 6. METHOD 3: RAPIDFUZZ
# --------------------------------------------------

def rapidfuzz_matching(skill_a, skill_b):

    score = fuzz.ratio(
        skill_a.lower().strip(),
        skill_b.lower().strip(),
    )

    prediction = int(score >= FUZZY_THRESHOLD)

    return prediction, score


# --------------------------------------------------
# 7. APPLY ALL METHODS
# --------------------------------------------------

def apply_matching_methods(df):

    results = df.copy()

    exact_predictions = []
    jaccard_predictions = []
    jaccard_scores = []
    fuzzy_predictions = []
    fuzzy_scores = []

    for row in results.itertuples(index=False):

        exact_prediction = exact_canonical_matching(
            row.jd_skill,
            row.cv_skill,
        )

        jaccard_prediction, jaccard_score = (
            jaccard_matching(
                row.jd_skill,
                row.cv_skill,
            )
        )

        fuzzy_prediction, fuzzy_score = (
            rapidfuzz_matching(
                row.jd_skill,
                row.cv_skill,
            )
        )

        exact_predictions.append(exact_prediction)

        jaccard_predictions.append(jaccard_prediction)
        jaccard_scores.append(jaccard_score)

        fuzzy_predictions.append(fuzzy_prediction)
        fuzzy_scores.append(fuzzy_score)

    results["exact_prediction"] = exact_predictions

    results["jaccard_score"] = jaccard_scores
    results["jaccard_prediction"] = jaccard_predictions

    results["rapidfuzz_score"] = fuzzy_scores
    results["rapidfuzz_prediction"] = fuzzy_predictions

    return results


# --------------------------------------------------
# 8. CALCULATE EVALUATION METRICS
# --------------------------------------------------

def evaluate_method(y_true, y_pred):

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "f1_score": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).tolist(),
    }


def evaluate_all_methods(df):

    y_true = df["label"].to_numpy()

    methods = {
        "exact_canonical": "exact_prediction",
        "jaccard": "jaccard_prediction",
        "rapidfuzz": "rapidfuzz_prediction",
    }

    metrics = {}

    for method_name, prediction_column in methods.items():

        y_pred = df[prediction_column].to_numpy()

        metrics[method_name] = evaluate_method(
            y_true,
            y_pred,
        )

    return metrics


# --------------------------------------------------
# 9. FAILURE CASE ANALYSIS
# --------------------------------------------------

def generate_failure_cases(df):

    prediction_columns = {
        "exact_canonical": "exact_prediction",
        "jaccard": "jaccard_prediction",
        "rapidfuzz": "rapidfuzz_prediction",
    }

    failure_frames = []

    for method, prediction_column in prediction_columns.items():

        failures = df[
            df["label"] != df[prediction_column]
        ].copy()

        failures["method"] = method

        failures["error_type"] = failures.apply(
            lambda row: (
                "False Positive"
                if row[prediction_column] == 1
                else "False Negative"
            ),
            axis=1,
        )

        failure_frames.append(failures)

    if failure_frames:
        return pd.concat(
            failure_frames,
            ignore_index=True,
        )

    return pd.DataFrame()


# --------------------------------------------------
# 10. SAVE REPORTS
# --------------------------------------------------

def save_results(df, metrics, failures):

    dataset_path = OUTPUT_DIR / "manual_skill_pairs.csv"

    metrics_path = OUTPUT_DIR / "skill_matching_metrics.json"

    failures_path = OUTPUT_DIR / "skill_matching_failures.csv"

    summary_path = OUTPUT_DIR / "skill_matching_summary.csv"

    df.to_csv(dataset_path, index=False)

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    failures.to_csv(failures_path, index=False)

    summary_rows = []

    for method, values in metrics.items():

        summary_rows.append({
            "method": method,
            "accuracy": values["accuracy"],
            "precision": values["precision"],
            "recall": values["recall"],
            "f1_score": values["f1_score"],
            "true_negative": values["confusion_matrix"][0][0],
            "false_positive": values["confusion_matrix"][0][1],
            "false_negative": values["confusion_matrix"][1][0],
            "true_positive": values["confusion_matrix"][1][1],
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(summary_path, index=False)

    print("\nMETRIC COMPARISON")

    print(summary_df.to_string(index=False))

    print("\nFAILURE CASES")

    if failures.empty:
        print("No failure cases found.")
    else:
        print(
            failures[
                [
                    "method",
                    "jd_skill",
                    "cv_skill",
                    "label",
                    "error_type",
                ]
            ].head(20).to_string(index=False)
        )

    print("\nREPORTS SAVED:")
    print(dataset_path)
    print(metrics_path)
    print(failures_path)
    print(summary_path)


# --------------------------------------------------
# 11. MAIN
# --------------------------------------------------

def main():

    print("=" * 70)
    print("C3 MANUAL SKILL MATCHING EVALUATION")
    print("=" * 70)

    df = build_labelled_dataset()

    print(f"\nTotal skill pairs: {len(df)}")
    print(f"Positive pairs: {(df['label'] == 1).sum()}")
    print(f"Negative pairs: {(df['label'] == 0).sum()}")

    results = apply_matching_methods(df)

    metrics = evaluate_all_methods(results)

    failures = generate_failure_cases(results)

    save_results(
        results,
        metrics,
        failures,
    )

    print("\n" + "=" * 70)
    print("C3 SKILL MATCHING EVALUATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
