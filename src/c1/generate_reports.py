
import json
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SPLIT_DIR = BASE_DIR / "data" / "splits"
OUTPUT_DIR = BASE_DIR / "outputs" / "c1"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CV_PATH = PROCESSED_DIR / "cleaned_resumes.csv"
JD_PATH = PROCESSED_DIR / "cleaned_job_descriptions.csv"
PAIRS_PATH = PROCESSED_DIR / "jd_cv_pairs.csv"

TRAIN_PATH = SPLIT_DIR / "train.csv"
VAL_PATH = SPLIT_DIR / "validation.csv"
TEST_PATH = SPLIT_DIR / "test.csv"

CLASS_CHART = OUTPUT_DIR / "class_distribution.png"
SPLIT_CHART = OUTPUT_DIR / "split_distribution.png"
STATS_PATH = OUTPUT_DIR / "corpus_statistics.json"


# ============================================================
# 2. LOAD DATASETS
# ============================================================

def load_datasets():

    print("\nLOADING DATASETS")

    cv_df = pd.read_csv(CV_PATH)
    jd_df = pd.read_csv(JD_PATH)
    pairs_df = pd.read_csv(PAIRS_PATH)

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print("CV dataset:", cv_df.shape)
    print("JD dataset:", jd_df.shape)
    print("Pairs dataset:", pairs_df.shape)

    return (
        cv_df,
        jd_df,
        pairs_df,
        train_df,
        val_df,
        test_df
    )


# ============================================================
# 3. CLASS DISTRIBUTION CHART
# ============================================================

def generate_class_distribution(pairs_df):

    print("\nGENERATING CLASS DISTRIBUTION CHART")

    label_counts = (
        pairs_df["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    labels = [
        "Negative (0)",
        "Positive (1)"
    ]

    counts = label_counts.values

    percentages = (
        counts / len(pairs_df)
    ) * 100

    plt.figure(figsize=(9, 6))

    bars = plt.bar(
        labels,
        counts,
        width=0.55
    )

    plt.title(
        "JD-CV Pair Class Distribution",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Class Label", fontsize=12)

    plt.ylabel("Number of Pairs", fontsize=12)

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    for bar, count, percentage in zip(
        bars,
        counts,
        percentages
    ):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count}\n({percentage:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=11
        )

    plt.tight_layout()

    plt.savefig(
        CLASS_CHART,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("[SAVED]", CLASS_CHART)


# ============================================================
# 4. TRAIN / VALIDATION / TEST DISTRIBUTION
# ============================================================

def generate_split_distribution(
    train_df,
    val_df,
    test_df
):

    print("\nGENERATING SPLIT DISTRIBUTION CHART")

    datasets = {
        "Train": train_df,
        "Validation": val_df,
        "Test": test_df
    }

    positive_counts = []
    negative_counts = []

    for name, df in datasets.items():

        positive_counts.append(
            int((df["label"] == 1).sum())
        )

        negative_counts.append(
            int((df["label"] == 0).sum())
        )

    splits = list(datasets.keys())

    plt.figure(figsize=(10, 6))

    plt.bar(
        splits,
        negative_counts,
        label="Negative (0)"
    )

    plt.bar(
        splits,
        positive_counts,
        bottom=negative_counts,
        label="Positive (1)"
    )

    for i in range(len(splits)):

        total = (
            positive_counts[i] +
            negative_counts[i]
        )

        plt.text(
            i,
            negative_counts[i] / 2,
            str(negative_counts[i]),
            ha="center",
            va="center",
            fontsize=10
        )

        plt.text(
            i,
            negative_counts[i] +
            positive_counts[i] / 2,
            str(positive_counts[i]),
            ha="center",
            va="center",
            fontsize=10
        )

        plt.text(
            i,
            total + 15,
            f"Total: {total}",
            ha="center",
            fontsize=10
        )

    plt.title(
        "Class Distribution Across Dataset Splits",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Dataset Split", fontsize=12)

    plt.ylabel("Number of JD-CV Pairs", fontsize=12)

    plt.legend()

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    plt.tight_layout()

    plt.savefig(
        SPLIT_CHART,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("[SAVED]", SPLIT_CHART)


# ============================================================
# 5. VOCABULARY STATISTICS
# ============================================================

def calculate_vocabulary_statistics(
    cv_df,
    jd_df
):

    cv_tokens = []

    jd_tokens = []

    for text in cv_df["raw_text_processed"].fillna(""):

        cv_tokens.extend(text.split())

    for text in jd_df["jd_processed"].fillna(""):

        jd_tokens.extend(text.split())

    cv_vocabulary = set(cv_tokens)

    jd_vocabulary = set(jd_tokens)

    combined_vocabulary = (
        cv_vocabulary | jd_vocabulary
    )

    return {

        "cv_total_tokens": len(cv_tokens),

        "jd_total_tokens": len(jd_tokens),

        "cv_vocabulary_size": len(cv_vocabulary),

        "jd_vocabulary_size": len(jd_vocabulary),

        "combined_vocabulary_size": len(
            combined_vocabulary
        )

    }


# ============================================================
# 6. SPLIT STATISTICS
# ============================================================

def calculate_split_statistics(df):

    return {

        "total_pairs": int(len(df)),

        "unique_candidates": int(
            df["candidate_id"].nunique()
        ),

        "positive_pairs": int(
            (df["label"] == 1).sum()
        ),

        "negative_pairs": int(
            (df["label"] == 0).sum()
        ),

        "positive_percentage": round(
            float((df["label"] == 1).mean() * 100),
            2
        ),

        "negative_percentage": round(
            float((df["label"] == 0).mean() * 100),
            2
        )

    }


# ============================================================
# 7. COMPLETE CORPUS STATISTICS
# ============================================================

def generate_corpus_statistics(
    cv_df,
    jd_df,
    pairs_df,
    train_df,
    val_df,
    test_df
):

    print("\nCALCULATING CORPUS STATISTICS")

    vocabulary_stats = calculate_vocabulary_statistics(
        cv_df,
        jd_df
    )

    family_distribution = {
        str(key): int(value)
        for key, value in
        cv_df["job_family"].value_counts().items()
    }

    positive_count = int(
        (pairs_df["label"] == 1).sum()
    )

    negative_count = int(
        (pairs_df["label"] == 0).sum()
    )

    total_pairs = len(pairs_df)

    statistics = {

        "project": "Job-Candidate Matching Engine",

        "component": "C1 - Data Preparation",

        "random_seed": SEED,

        "corpus": {

            "total_cv_documents": int(len(cv_df)),

            "total_jd_documents": int(len(jd_df)),

            "total_documents": int(
                len(cv_df) + len(jd_df)
            ),

            "total_candidates": int(
                cv_df["candidate_id"].nunique()
            ),

            "total_job_families": int(
                cv_df["job_family"].nunique()
            )

        },

        "job_family_distribution": family_distribution,

        "vocabulary_statistics": vocabulary_stats,

        "jd_cv_pairs": {

            "total_pairs": int(total_pairs),

            "positive_pairs": positive_count,

            "negative_pairs": negative_count,

            "positive_percentage": round(
                positive_count / total_pairs * 100,
                2
            ),

            "negative_percentage": round(
                negative_count / total_pairs * 100,
                2
            )

        },

        "dataset_splits": {

            "train": calculate_split_statistics(
                train_df
            ),

            "validation": calculate_split_statistics(
                val_df
            ),

            "test": calculate_split_statistics(
                test_df
            )

        },

        "experimental_design": {

            "split_strategy": "Candidate-level stratified split",

            "train_percentage": 70,

            "validation_percentage": 15,

            "test_percentage": 15,

            "random_seed": SEED,

            "labeling_strategy": (
                "Positive if JD job family matches "
                "candidate job family; otherwise negative."
            ),

            "labeling_limitation": (
                "Job-family labels are proxy labels, "
                "not actual recruiter judgements."
            ),

            "dataset_limitation": (
                "Synthetic CVs and JDs use templated "
                "language and may not represent real-world "
                "recruitment data diversity."
            )

        }

    }

    return statistics


# ============================================================
# 8. VALIDATION
# ============================================================

def validate_reports(
    cv_df,
    jd_df,
    pairs_df,
    train_df,
    val_df,
    test_df,
    statistics
):

    print("\nVALIDATING REPORTS")

    assert len(cv_df) == 300

    assert len(jd_df) == 6

    assert len(pairs_df) == 1800

    assert statistics["jd_cv_pairs"]["positive_pairs"] == 300

    assert statistics["jd_cv_pairs"]["negative_pairs"] == 1500

    assert statistics["vocabulary_statistics"][
        "combined_vocabulary_size"
    ] == 208

    assert len(train_df) == 1260

    assert len(val_df) == 270

    assert len(test_df) == 270

    assert (
        statistics["dataset_splits"]["train"]["unique_candidates"]
        == 210
    )

    assert (
        statistics["dataset_splits"]["validation"]["unique_candidates"]
        == 45
    )

    assert (
        statistics["dataset_splits"]["test"]["unique_candidates"]
        == 45
    )

    print("[PASS] Corpus statistics")

    print("[PASS] Vocabulary statistics")

    print("[PASS] Class distribution")

    print("[PASS] Dataset split statistics")

    print("[PASS] Candidate distribution")


# ============================================================
# 9. MAIN PIPELINE
# ============================================================

def main():

    print("\nSTARTING C1 REPORT GENERATION")

    print("=" * 60)

    (
        cv_df,
        jd_df,
        pairs_df,
        train_df,
        val_df,
        test_df
    ) = load_datasets()

    # Generate visualisations.
    generate_class_distribution(
        pairs_df
    )

    generate_split_distribution(
        train_df,
        val_df,
        test_df
    )

    # Generate statistics.
    statistics = generate_corpus_statistics(
        cv_df,
        jd_df,
        pairs_df,
        train_df,
        val_df,
        test_df
    )

    # Validate report values.
    validate_reports(
        cv_df,
        jd_df,
        pairs_df,
        train_df,
        val_df,
        test_df,
        statistics
    )

    # Save JSON.
    with open(
        STATS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            statistics,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)

    print("C1 REPORT GENERATION COMPLETED")

    print("=" * 60)

    print("\nGENERATED FILES")

    print(CLASS_CHART)

    print(SPLIT_CHART)

    print(STATS_PATH)


if __name__ == "__main__":

    main()
