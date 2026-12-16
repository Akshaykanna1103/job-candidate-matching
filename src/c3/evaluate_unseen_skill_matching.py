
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
)

from .skill_lexicon import normalize_skill


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT_DIR / "outputs/c3/unseen_skill_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

JACCARD_THRESHOLD = 0.50
RAPIDFUZZ_THRESHOLD = 85


# --------------------------------------------------
# INDEPENDENTLY CURATED POSITIVE PAIRS
# --------------------------------------------------

# These are intended to be equivalent expressions.
# They are deliberately different from the aliases
# used in the original evaluation.

POSITIVE_PAIRS = [
    ("continuous integration", "CI"),
    ("continuous delivery", "CD"),
    ("infrastructure as code", "IaC"),
    ("business intelligence", "BI"),
    ("extract transform load", "ETL"),
    ("extract load transform", "ELT"),
    ("user experience design", "UX design"),
    ("user interface design", "UI design"),
    ("single page application", "SPA"),
    ("server side rendering", "SSR"),
    ("static site generation", "SSG"),
    ("object relational mapping", "ORM"),
    ("create read update delete", "CRUD"),
    ("role based access control", "RBAC"),
    ("attribute based access control", "ABAC"),
    ("domain name system", "DNS"),
    ("hypertext transfer protocol", "HTTP"),
    ("transport layer security", "TLS"),
    ("transmission control protocol", "TCP"),
    ("user datagram protocol", "UDP"),
    ("representational state transfer", "REST"),
    ("javascript object notation", "JSON"),
    ("extensible markup language", "XML"),
    ("asynchronous programming", "async programming"),
    ("event driven architecture", "event based architecture"),
    ("microservice architecture", "microservices architecture"),
    ("distributed version control", "distributed source control"),
    ("automated software deployment", "deployment automation"),
    ("application performance monitoring", "APM"),
    ("end to end testing", "E2E testing"),
    ("unit testing", "component level testing"),
    ("acceptance testing", "user acceptance testing"),
    ("natural language generation", "NLG"),
    ("named entity recognition", "NER"),
    ("optical character recognition", "OCR"),
    ("automatic speech recognition", "ASR"),
    ("text to speech", "TTS"),
    ("speech to text", "STT"),
    ("principal component analysis", "PCA"),
    ("linear discriminant analysis", "LDA"),
    ("support vector machine", "SVM"),
    ("k nearest neighbors", "KNN"),
    ("convolutional neural network", "CNN"),
    ("recurrent neural network", "RNN"),
    ("long short term memory", "LSTM"),
    ("gated recurrent unit", "GRU"),
    ("generative adversarial network", "GAN"),
    ("reinforcement learning from human feedback", "RLHF"),
    ("multi factor authentication", "MFA"),
    ("single sign on", "SSO"),
]


# --------------------------------------------------
# INDEPENDENTLY CURATED NEGATIVE PAIRS
# --------------------------------------------------

# These pairs are related in meaning or domain,
# but they are not equivalent skills.

NEGATIVE_PAIRS = [
    ("continuous integration", "continuous monitoring"),
    ("continuous delivery", "continuous deployment"),
    ("infrastructure as code", "configuration management"),
    ("business intelligence", "business analytics"),
    ("extract transform load", "data ingestion"),
    ("user experience design", "user interface design"),
    ("single page application", "progressive web application"),
    ("server side rendering", "client side rendering"),
    ("static site generation", "dynamic page rendering"),
    ("object relational mapping", "database normalization"),
    ("create read update delete", "database indexing"),
    ("role based access control", "attribute based access control"),
    ("domain name system", "dynamic host configuration protocol"),
    ("hypertext transfer protocol", "file transfer protocol"),
    ("transport layer security", "secure shell"),
    ("transmission control protocol", "user datagram protocol"),
    ("representational state transfer", "remote procedure call"),
    ("javascript object notation", "yaml"),
    ("extensible markup language", "hypertext markup language"),
    ("asynchronous programming", "parallel programming"),
    ("event driven architecture", "layered architecture"),
    ("microservice architecture", "monolithic architecture"),
    ("distributed version control", "centralized version control"),
    ("automated software deployment", "automated software testing"),
    ("application performance monitoring", "application security monitoring"),
    ("end to end testing", "unit testing"),
    ("acceptance testing", "regression testing"),
    ("natural language generation", "natural language understanding"),
    ("named entity recognition", "sentiment analysis"),
    ("optical character recognition", "image classification"),
    ("automatic speech recognition", "speaker recognition"),
    ("text to speech", "speech to text"),
    ("principal component analysis", "factor analysis"),
    ("linear discriminant analysis", "logistic regression"),
    ("support vector machine", "random forest"),
    ("k nearest neighbors", "k means clustering"),
    ("convolutional neural network", "recurrent neural network"),
    ("long short term memory", "gated recurrent unit"),
    ("generative adversarial network", "variational autoencoder"),
    ("reinforcement learning from human feedback", "supervised fine tuning"),
    ("multi factor authentication", "single sign on"),
    ("single sign on", "passwordless authentication"),
    ("database replication", "database sharding"),
    ("data warehousing", "data lake architecture"),
    ("load balancing", "auto scaling"),
    ("containerization", "virtualization"),
    ("message queuing", "event streaming"),
    ("data encryption", "data compression"),
    ("static code analysis", "dynamic code analysis"),
    ("blue green deployment", "canary deployment"),
]


# --------------------------------------------------
# TOKENIZATION AND SIMILARITY
# --------------------------------------------------

def tokenize(text):
    return set(
        re.findall(r"[a-z0-9+#.]+", text.lower())
    )


def jaccard_similarity(a, b):

    tokens_a = tokenize(a)
    tokens_b = tokenize(b)

    if not tokens_a or not tokens_b:
        return 0.0

    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


# --------------------------------------------------
# VALIDATE INDEPENDENCE FROM THE LEXICON
# --------------------------------------------------

def validate_independence(df):

    already_covered = []

    for row in df.itertuples(index=False):

        normalized_a = normalize_skill(row.jd_skill)
        normalized_b = normalize_skill(row.cv_skill)

        if normalized_a == normalized_b:
            already_covered.append({
                "jd_skill": row.jd_skill,
                "cv_skill": row.cv_skill,
                "label": row.label,
                "normalized_value": normalized_a,
            })

    if already_covered:

        print("\nPAIRS ALREADY COVERED BY THE LEXICON:")

        for item in already_covered:
            print(item)

        raise ValueError(
            "Independent evaluation stopped. "
            "Remove or replace pairs already mapped "
            "to the same canonical skill."
        )

    print(
        "\n[PASS] No pair is already mapped to the "
        "same canonical skill by the existing lexicon."
    )


# --------------------------------------------------
# BUILD DATASET
# --------------------------------------------------

def build_dataset():

    rows = []

    for a, b in POSITIVE_PAIRS:
        rows.append({
            "jd_skill": a,
            "cv_skill": b,
            "label": 1,
        })

    for a, b in NEGATIVE_PAIRS:
        rows.append({
            "jd_skill": a,
            "cv_skill": b,
            "label": 0,
        })

    df = pd.DataFrame(rows)

    if len(df) != 100:
        raise ValueError(
            f"Expected 100 pairs, found {len(df)}"
        )

    if df.duplicated(
        subset=["jd_skill", "cv_skill"]
    ).any():
        raise ValueError("Duplicate pairs detected.")

    validate_independence(df)

    return df


# --------------------------------------------------
# MATCHING METHODS
# --------------------------------------------------

def exact_canonical(a, b):

    return int(
        normalize_skill(a) == normalize_skill(b)
    )


def jaccard_match(a, b):

    score = jaccard_similarity(a, b)

    return (
        int(score >= JACCARD_THRESHOLD),
        score,
    )


def rapidfuzz_match(a, b):

    score = fuzz.ratio(
        a.lower().strip(),
        b.lower().strip(),
    )

    return (
        int(score >= RAPIDFUZZ_THRESHOLD),
        score,
    )


# --------------------------------------------------
# APPLY METHODS
# --------------------------------------------------

def apply_methods(df):

    results = df.copy()

    exact = []
    jaccard_predictions = []
    jaccard_scores = []
    fuzzy_predictions = []
    fuzzy_scores = []

    for row in results.itertuples(index=False):

        exact.append(
            exact_canonical(
                row.jd_skill,
                row.cv_skill,
            )
        )

        j_prediction, j_score = jaccard_match(
            row.jd_skill,
            row.cv_skill,
        )

        f_prediction, f_score = rapidfuzz_match(
            row.jd_skill,
            row.cv_skill,
        )

        jaccard_predictions.append(j_prediction)
        jaccard_scores.append(j_score)

        fuzzy_predictions.append(f_prediction)
        fuzzy_scores.append(f_score)

    results["exact_prediction"] = exact

    results["jaccard_score"] = jaccard_scores
    results["jaccard_prediction"] = jaccard_predictions

    results["rapidfuzz_score"] = fuzzy_scores
    results["rapidfuzz_prediction"] = fuzzy_predictions

    return results


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_method(y_true, y_pred):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "confusion_matrix": matrix.tolist(),
    }


def evaluate_all(df):

    y_true = df["label"].to_numpy()

    columns = {
        "exact_canonical": "exact_prediction",
        "jaccard": "jaccard_prediction",
        "rapidfuzz": "rapidfuzz_prediction",
    }

    metrics = {}

    for method, column in columns.items():

        metrics[method] = evaluate_method(
            y_true,
            df[column].to_numpy(),
        )

    return metrics


# --------------------------------------------------
# FAILURE ANALYSIS
# --------------------------------------------------

def extract_failures(df):

    columns = {
        "exact_canonical": "exact_prediction",
        "jaccard": "jaccard_prediction",
        "rapidfuzz": "rapidfuzz_prediction",
    }

    all_failures = []

    for method, column in columns.items():

        failures = df[
            df["label"] != df[column]
        ].copy()

        failures["method"] = method

        failures["error_type"] = failures.apply(
            lambda row: (
                "False Positive"
                if row[column] == 1
                else "False Negative"
            ),
            axis=1,
        )

        all_failures.append(failures)

    return pd.concat(
        all_failures,
        ignore_index=True,
    )


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

def save_outputs(df, metrics, failures):

    df.to_csv(
        OUTPUT_DIR / "unseen_skill_pairs.csv",
        index=False,
    )

    failures.to_csv(
        OUTPUT_DIR / "unseen_skill_failures.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "unseen_skill_metrics.json",
        "w",
    ) as file:
        json.dump(metrics, file, indent=4)

    summary = []

    for method, values in metrics.items():

        tn, fp = values["confusion_matrix"][0]
        fn, tp = values["confusion_matrix"][1]

        summary.append({
            "method": method,
            "accuracy": values["accuracy"],
            "precision": values["precision"],
            "recall": values["recall"],
            "f1_score": values["f1_score"],
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        OUTPUT_DIR / "unseen_skill_summary.csv",
        index=False,
    )

    print("\nINDEPENDENT EVALUATION RESULTS")
    print(summary_df.to_string(index=False))

    print("\nFAILURE EXAMPLES")

    if failures.empty:
        print("No errors found.")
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
            ].head(30).to_string(index=False)
        )

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 70)
    print("C3 INDEPENDENT UNSEEN SKILL EVALUATION")
    print("=" * 70)

    df = build_dataset()

    print(f"\nTotal pairs: {len(df)}")
    print(f"Equivalent pairs: {(df.label == 1).sum()}")
    print(f"Non-equivalent pairs: {(df.label == 0).sum()}")

    results = apply_methods(df)

    metrics = evaluate_all(results)

    failures = extract_failures(results)

    save_outputs(
        results,
        metrics,
        failures,
    )

    print("\nINDEPENDENT EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
