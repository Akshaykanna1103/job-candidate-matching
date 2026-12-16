
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT_DIR / "outputs/c7/feedback_dataset.csv"
OUTPUT_DIR = ROOT_DIR / "data/processed/c7"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = OUTPUT_DIR / "feedback_train.csv"
VALIDATION_FILE = OUTPUT_DIR / "feedback_validation.csv"
TEST_FILE = OUTPUT_DIR / "feedback_test.csv"

STATISTICS_FILE = OUTPUT_DIR / "feedback_split_statistics.json"

# Preserve sentiment-related negation.
NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor",
    "cannot", "can't", "couldn't", "didn't",
    "doesn't", "don't", "isn't", "wasn't",
    "weren't", "wouldn't", "shouldn't",
    "won't", "without"
}


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_feedback(text):

    text = str(text).lower()

    # Remove URLs and email addresses.
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)

    # Preserve technical terms and useful punctuation.
    text = text.replace("c++", "cplusplus")
    text = text.replace("c#", "csharp")
    text = text.replace(".net", "dotnet")
    text = text.replace("node.js", "nodejs")

    # Remove unwanted characters.
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_feedback(text):

    normalized = normalize_feedback(text)

    tokens = normalized.split()

    # Retain negation words.
    tokens = [
        token for token in tokens
        if token not in NEGATION_WORDS or token in NEGATION_WORDS
    ]

    return tokens


# ============================================================
# LOAD AND VALIDATE DATASET
# ============================================================

def load_dataset():

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "feedback_id",
        "feedback_text",
        "sentiment",
        "label"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if df["feedback_id"].duplicated().any():
        raise ValueError("Duplicate feedback IDs detected.")

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected sentiment labels detected.")

    # Confirm that identical texts never have conflicting labels.
    label_counts = df.groupby("feedback_text")["label"].nunique()

    if (label_counts > 1).any():
        raise ValueError(
            "Identical feedback texts have conflicting labels."
        )

    return df


# ============================================================
# UNIQUE-TEXT STRATIFIED SPLITTING
# ============================================================

def create_leakage_safe_splits(df):

    # One row per unique feedback text.
    unique_df = (
        df[["feedback_text", "label"]]
        .drop_duplicates(subset=["feedback_text"])
        .reset_index(drop=True)
    )

    # First split: 70% training, 30% temporary.
    train_unique, temporary_unique = train_test_split(
        unique_df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=unique_df["label"]
    )

    # Second split: 15% validation, 15% test.
    validation_unique, test_unique = train_test_split(
        temporary_unique,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temporary_unique["label"]
    )

    # Assign each unique text to exactly one partition.
    split_mapping = {}

    for text in train_unique["feedback_text"]:
        split_mapping[text] = "train"

    for text in validation_unique["feedback_text"]:
        split_mapping[text] = "validation"

    for text in test_unique["feedback_text"]:
        split_mapping[text] = "test"

    # Map every original record, including duplicates.
    df = df.copy()

    df["split"] = df["feedback_text"].map(split_mapping)

    if df["split"].isna().any():
        raise ValueError("Some feedback records were not assigned.")

    train_df = df[df["split"] == "train"].copy()
    validation_df = df[df["split"] == "validation"].copy()
    test_df = df[df["split"] == "test"].copy()

    return train_df, validation_df, test_df


# ============================================================
# PREPROCESS ALL PARTITIONS
# ============================================================

def preprocess_partition(df):

    df = df.copy()

    df["normalized_text"] = df["feedback_text"].apply(
        normalize_feedback
    )

    df["tokens"] = df["normalized_text"].apply(
        tokenize_feedback
    )

    df["processed_text"] = df["tokens"].apply(
        lambda tokens: " ".join(tokens)
    )

    df["token_count"] = df["tokens"].apply(len)

    return df


# ============================================================
# LEAKAGE VALIDATION
# ============================================================

def validate_splits(train_df, validation_df, test_df):

    train_texts = set(train_df["feedback_text"])
    validation_texts = set(validation_df["feedback_text"])
    test_texts = set(test_df["feedback_text"])

    assert train_texts.isdisjoint(validation_texts)
    assert train_texts.isdisjoint(test_texts)
    assert validation_texts.isdisjoint(test_texts)

    assert len(train_df) + len(validation_df) + len(test_df) == 400

    assert (
        train_df["label"].value_counts().sum()
        + validation_df["label"].value_counts().sum()
        + test_df["label"].value_counts().sum()
    ) == 400

    print("\nLeakage validation: PASSED")
    print("No identical feedback text occurs across different splits.")


# ============================================================
# STATISTICS
# ============================================================

def generate_statistics(train_df, validation_df, test_df):

    statistics = {}

    for name, partition in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df)
    ]:

        statistics[name] = {
            "total_records": int(len(partition)),
            "unique_feedback_texts": int(
                partition["feedback_text"].nunique()
            ),
            "positive_samples": int(
                (partition["label"] == 1).sum()
            ),
            "negative_samples": int(
                (partition["label"] == 0).sum()
            ),
            "average_tokens": round(
                float(partition["token_count"].mean()), 2
            )
        }

    statistics["total_records"] = int(
        len(train_df) + len(validation_df) + len(test_df)
    )

    statistics["total_unique_texts"] = int(
        train_df["feedback_text"].nunique()
        + validation_df["feedback_text"].nunique()
        + test_df["feedback_text"].nunique()
    )

    statistics["random_state"] = RANDOM_STATE

    return statistics


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========== C7 PREPROCESSING ==========")

    df = load_dataset()

    print("Original records:", len(df))
    print("Unique feedback texts:", df["feedback_text"].nunique())

    train_df, validation_df, test_df = create_leakage_safe_splits(df)

    train_df = preprocess_partition(train_df)
    validation_df = preprocess_partition(validation_df)
    test_df = preprocess_partition(test_df)

    validate_splits(train_df, validation_df, test_df)

    train_df.to_csv(TRAIN_FILE, index=False)
    validation_df.to_csv(VALIDATION_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    statistics = generate_statistics(
        train_df,
        validation_df,
        test_df
    )

    with open(STATISTICS_FILE, "w") as file:
        json.dump(statistics, file, indent=4)

    print("\n========== SPLIT STATISTICS ==========")

    for name in ["train", "validation", "test"]:

        print(f"\n{name.upper()}")

        for key, value in statistics[name].items():
            print(f"{key}: {value}")

    print("\n========== OUTPUT FILES ==========")
    print(TRAIN_FILE)
    print(VALIDATION_FILE)
    print(TEST_FILE)
    print(STATISTICS_FILE)

    print("\nC7 preprocessing completed successfully.")


if __name__ == "__main__":
    main()
