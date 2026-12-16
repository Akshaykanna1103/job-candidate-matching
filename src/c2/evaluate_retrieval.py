
import json
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

TFIDF_DIR = ROOT_DIR / "outputs/c2/tfidf"
WORD2VEC_DIR = ROOT_DIR / "outputs/c2/word2vec_pooling"

OUTPUT_DIR = ROOT_DIR / "outputs/c2/retrieval_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

WORD2VEC_EXPERIMENTS = [
    "cbow_dim100_window5",
    "cbow_dim100_window10",
    "cbow_dim200_window5",
    "cbow_dim200_window10",
    "skipgram_dim100_window5",
    "skipgram_dim100_window10",
    "skipgram_dim200_window5",
    "skipgram_dim200_window10",
]

POOLING_METHODS = ["mean", "tfidf_weighted"]

K_PRECISION = 5
K_NDCG = 10


# --------------------------------------------------
# 2. RANKING METRICS
# --------------------------------------------------

def precision_at_k(relevance, k=5):

    top_k = relevance[:k]

    if len(top_k) == 0:
        return 0.0

    return float(np.sum(top_k) / k)


def recall_at_k(relevance, k=5):

    total_relevant = np.sum(relevance)

    if total_relevant == 0:
        return 0.0

    return float(np.sum(relevance[:k]) / total_relevant)


def average_precision(relevance):

    total_relevant = np.sum(relevance)

    if total_relevant == 0:
        return 0.0

    cumulative_relevant = np.cumsum(relevance)

    ranks = np.arange(1, len(relevance) + 1)

    precision_values = cumulative_relevant / ranks

    relevant_precision_values = (
        precision_values * relevance
    )

    return float(
        np.sum(relevant_precision_values) / total_relevant
    )


def ndcg_at_k(relevance, k=10):

    relevance = np.asarray(relevance[:k], dtype=float)

    if len(relevance) == 0:
        return 0.0

    discounts = np.log2(np.arange(2, len(relevance) + 2))

    gains = (2 ** relevance - 1) / discounts

    dcg = np.sum(gains)

    ideal_relevance = np.sort(relevance)[::-1]

    ideal_gains = (
        (2 ** ideal_relevance - 1) / discounts
    )

    idcg = np.sum(ideal_gains)

    if idcg == 0:
        return 0.0

    return float(dcg / idcg)


def mean_reciprocal_rank(relevance):

    relevant_positions = np.where(
        np.asarray(relevance) == 1
    )[0]

    if len(relevant_positions) == 0:
        return 0.0

    first_relevant_rank = relevant_positions[0] + 1

    return float(1 / first_relevant_rank)


# --------------------------------------------------
# 3. EVALUATE ONE JOB DESCRIPTION
# --------------------------------------------------

def evaluate_job_description(group, method, split):

    ranked = group.sort_values(
        by=["similarity", "candidate_id"],
        ascending=[False, True],
        kind="mergesort",
    )

    relevance = ranked["label"].astype(int).to_numpy()

    metrics = {
        "method": method,
        "split": split,
        "jd_id": ranked["jd_id"].iloc[0],
        "candidate_count": len(ranked),
        "relevant_candidates": int(np.sum(relevance)),

        "precision_at_5": precision_at_k(
            relevance, K_PRECISION
        ),

        "recall_at_5": recall_at_k(
            relevance, K_PRECISION
        ),

        "average_precision": average_precision(
            relevance
        ),

        "ndcg_at_10": ndcg_at_k(
            relevance, K_NDCG
        ),

        "mrr": mean_reciprocal_rank(relevance),
    }

    return metrics


# --------------------------------------------------
# 4. EVALUATE ONE SIMILARITY DATASET
# --------------------------------------------------

def evaluate_similarity_file(path, method, split):

    if not path.exists():
        raise FileNotFoundError(
            f"Similarity file not found: {path}"
        )

    df = pd.read_csv(path)

    # Normalize similarity column names across methods.
    similarity_columns = [
        "similarity",
        "tfidf_cosine_similarity",
        "cosine_similarity",
        "tfidf_similarity",
    ]

    if "similarity" not in df.columns:

        for column in similarity_columns:

            if column in df.columns:

                df = df.rename(
                    columns={column: "similarity"}
                )

                break

    # Required columns.
    required_columns = [
        "candidate_id",
        "jd_id",
        "label",
        "similarity",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {path.name}: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    # Validate duplicate pairs.
    if df.duplicated(
        subset=["candidate_id", "jd_id"]
    ).any():

        raise ValueError(
            f"Duplicate candidate-JD pairs in {path}"
        )

    # Validate missing similarity values.
    if df["similarity"].isna().any():

        raise ValueError(
            f"Missing similarity values in {path}"
        )

    # Validate relevance labels.
    if not set(df["label"].unique()).issubset({0, 1}):

        raise ValueError(
            f"Unexpected relevance labels in {path}"
        )

    results = []

    for _, group in df.groupby("jd_id"):

        result = evaluate_job_description(
            group,
            method,
            split,
        )

        results.append(result)

    return results


# --------------------------------------------------
# 5. BUILD EXPERIMENT PATHS
# --------------------------------------------------

def get_experiment_files(split):

    files = []

    # TF-IDF baseline.
    tfidf_path = TFIDF_DIR / f"{split}_similarities.csv"

    files.append({
        "method": "TF-IDF baseline",
        "path": tfidf_path,
    })

    # Word2Vec experiments.
    for experiment in WORD2VEC_EXPERIMENTS:

        for pooling in POOLING_METHODS:

            filename = (
                f"{pooling}_{split}_similarities.csv"
            )

            path = (
                WORD2VEC_DIR
                / experiment
                / filename
            )

            method = f"{experiment}_{pooling}"

            files.append({
                "method": method,
                "path": path,
            })

    return files


# --------------------------------------------------
# 6. RUN ALL EVALUATIONS
# --------------------------------------------------

def run_evaluation():

    all_results = []

    for split in SPLITS:

        print("\n" + "=" * 75)
        print(f"EVALUATING {split.upper()} SPLIT")
        print("=" * 75)

        experiment_files = get_experiment_files(split)

        for experiment in experiment_files:

            print(f"Evaluating: {experiment['method']}")

            results = evaluate_similarity_file(
                experiment["path"],
                experiment["method"],
                split,
            )

            all_results.extend(results)

            print(
                f"Completed: {len(results)} job descriptions"
            )

    return pd.DataFrame(all_results)


# --------------------------------------------------
# 7. AGGREGATE METRICS
# --------------------------------------------------

def create_summary(results_df):

    metric_columns = [
        "precision_at_5",
        "recall_at_5",
        "average_precision",
        "ndcg_at_10",
        "mrr",
    ]

    summary = (
        results_df
        .groupby(["split", "method"])[metric_columns]
        .mean()
        .reset_index()
    )

    return summary


# --------------------------------------------------
# 8. SAVE OUTPUTS
# --------------------------------------------------

def save_results(results_df, summary):

    results_df.to_csv(
        OUTPUT_DIR / "per_job_description_metrics.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "retrieval_metrics_summary.csv",
        index=False,
    )

    validation_summary = summary[
        summary["split"] == "validation"
    ].sort_values(
        by="ndcg_at_10",
        ascending=False,
    )

    test_summary = summary[
        summary["split"] == "test"
    ].sort_values(
        by="ndcg_at_10",
        ascending=False,
    )

    validation_summary.to_csv(
        OUTPUT_DIR / "validation_model_ranking.csv",
        index=False,
    )

    test_summary.to_csv(
        OUTPUT_DIR / "test_model_ranking.csv",
        index=False,
    )

    metadata = {
        "number_of_methods": int(
            summary["method"].nunique()
        ),
        "splits": SPLITS,
        "metrics": [
            "Precision@5",
            "Recall@5",
            "MAP",
            "NDCG@10",
            "MRR",
        ],
        "model_selection": (
            "Use validation metrics for model selection. "
            "Use test metrics for final evaluation."
        ),
    }

    with open(
        OUTPUT_DIR / "evaluation_metadata.json",
        "w",
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nVALIDATION RANKING")

    print(
        validation_summary.to_string(index=False)
    )

    print("\nTEST RANKING")

    print(
        test_summary.to_string(index=False)
    )


# --------------------------------------------------
# 9. MAIN
# --------------------------------------------------

def main():

    print("Starting retrieval evaluation...")

    results_df = run_evaluation()

    summary = create_summary(results_df)

    save_results(results_df, summary)

    print("\n" + "=" * 75)
    print("RETRIEVAL EVALUATION COMPLETED")
    print("=" * 75)

    print(
        f"Total per-JD evaluations: {len(results_df)}"
    )

    print(
        f"Methods evaluated: {summary['method'].nunique()}"
    )

    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
