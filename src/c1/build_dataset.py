
import json
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
SPLIT_DIR = BASE_DIR / "data" / "splits"
OUTPUT_DIR = BASE_DIR / "outputs" / "c1"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CV_INPUT = PROCESSED_DIR / "cleaned_resumes.csv"
JD_INPUT = PROCESSED_DIR / "cleaned_job_descriptions.csv"

PAIRS_OUTPUT = PROCESSED_DIR / "jd_cv_pairs.csv"

TRAIN_OUTPUT = SPLIT_DIR / "train.csv"
VAL_OUTPUT = SPLIT_DIR / "validation.csv"
TEST_OUTPUT = SPLIT_DIR / "test.csv"

STATS_OUTPUT = OUTPUT_DIR / "dataset_split_statistics.json"


# ============================================================
# 2. LOAD PROCESSED DATA
# ============================================================

def load_datasets():

    cv_df = pd.read_csv(CV_INPUT)

    jd_df = pd.read_csv(JD_INPUT)

    print("\nDATASETS LOADED")

    print("CV shape:", cv_df.shape)

    print("JD shape:", jd_df.shape)

    return cv_df, jd_df


# ============================================================
# 3. GENERATE ALL JD-CV PAIRS
# ============================================================

def generate_pairs(cv_df, jd_df):

    print("\nGENERATING JD-CV PAIRS")

    # Every candidate is evaluated against every JD.
    pairs = cv_df.merge(
        jd_df,
        how="cross",
        suffixes=("_cv", "_jd")
    )

    # Proxy binary label.
    pairs["label"] = (
        pairs["job_family_cv"] ==
        pairs["job_family_jd"]
    ).astype(int)

    # Rename family columns for clarity.
    pairs = pairs.rename(columns={
        "job_family_cv": "candidate_family",
        "job_family_jd": "jd_family"
    })

    # Select required fields.
    selected_columns = [
        "candidate_id",
        "jd_id",
        "candidate_family",
        "jd_family",
        "label",
        "skills_processed",
        "summary_processed",
        "experience_text_processed",
        "projects_processed",
        "raw_text_processed",
        "jd_processed"
    ]

    pairs = pairs[selected_columns].copy()

    print("Generated pair count:", len(pairs))

    return pairs


# ============================================================
# 4. SPLIT CANDIDATES BEFORE PAIR ASSIGNMENT
# ============================================================

def split_candidates(cv_df):

    # Keep one record per candidate.
    candidates = cv_df[
        ["candidate_id", "job_family"]
    ].drop_duplicates()

    # First: 70% training, 30% temporary.
    train_candidates, temporary_candidates = (
        train_test_split(
            candidates,
            test_size=0.30,
            random_state=SEED,
            stratify=candidates["job_family"]
        )
    )

    # Second: split remaining 30% equally.
    validation_candidates, test_candidates = (
        train_test_split(
            temporary_candidates,
            test_size=0.50,
            random_state=SEED,
            stratify=temporary_candidates["job_family"]
        )
    )

    train_ids = set(
        train_candidates["candidate_id"]
    )

    validation_ids = set(
        validation_candidates["candidate_id"]
    )

    test_ids = set(
        test_candidates["candidate_id"]
    )

    # Verify candidate-level separation.
    assert train_ids.isdisjoint(validation_ids)

    assert train_ids.isdisjoint(test_ids)

    assert validation_ids.isdisjoint(test_ids)

    print("\nCANDIDATE SPLIT")

    print("Training candidates:", len(train_ids))

    print("Validation candidates:", len(validation_ids))

    print("Test candidates:", len(test_ids))

    return train_ids, validation_ids, test_ids


# ============================================================
# 5. ASSIGN PAIRS TO SPLITS
# ============================================================

def assign_splits(pairs, train_ids, validation_ids, test_ids):

    pairs = pairs.copy()

    pairs["split"] = pairs["candidate_id"].map(
        lambda candidate_id:
            "train" if candidate_id in train_ids
            else "validation" if candidate_id in validation_ids
            else "test" if candidate_id in test_ids
            else "unknown"
    )

    assert (pairs["split"] != "unknown").all()

    train_df = pairs[
        pairs["split"] == "train"
    ].copy()

    validation_df = pairs[
        pairs["split"] == "validation"
    ].copy()

    test_df = pairs[
        pairs["split"] == "test"
    ].copy()

    return train_df, validation_df, test_df


# ============================================================
# 6. VALIDATE DATASET
# ============================================================

def validate_dataset(
    pairs,
    train_df,
    validation_df,
    test_df,
    train_ids,
    validation_ids,
    test_ids
):

    print("\n" + "=" * 60)

    print("DATASET VALIDATION")

    print("=" * 60)

    # Total pair count.
    assert len(pairs) == 1800

    # Label validation.
    assert set(pairs["label"].unique()) == {0, 1}

    # Positive labels.
    assert pairs["label"].sum() == 300

    # Negative labels.
    assert (pairs["label"] == 0).sum() == 1500

    # Split sizes.
    assert len(train_df) == 1260

    assert len(validation_df) == 270

    assert len(test_df) == 270

    # Candidate leakage checks.
    train_pair_ids = set(train_df["candidate_id"])

    validation_pair_ids = set(
        validation_df["candidate_id"]
    )

    test_pair_ids = set(test_df["candidate_id"])

    assert train_pair_ids.isdisjoint(
        validation_pair_ids
    )

    assert train_pair_ids.isdisjoint(
        test_pair_ids
    )

    assert validation_pair_ids.isdisjoint(
        test_pair_ids
    )

    # All pairs for a candidate must remain together.
    assert train_pair_ids == train_ids

    assert validation_pair_ids == validation_ids

    assert test_pair_ids == test_ids

    print("[PASS] 1800 JD-CV pairs generated")

    print("[PASS] 300 positive pairs")

    print("[PASS] 1500 negative pairs")

    print("[PASS] Train/validation/test sizes verified")

    print("[PASS] No candidate leakage")

    print("[PASS] Every candidate belongs to one split")

    print("\nALL DATASET VALIDATIONS PASSED")


# ============================================================
# 7. GENERATE STATISTICS
# ============================================================

def generate_statistics(
    pairs,
    train_df,
    validation_df,
    test_df
):

    statistics = {

        "random_seed": SEED,

        "total_candidates": int(
            pairs["candidate_id"].nunique()
        ),

        "total_job_descriptions": int(
            pairs["jd_id"].nunique()
        ),

        "total_pairs": int(len(pairs)),

        "positive_pairs": int(
            (pairs["label"] == 1).sum()
        ),

        "negative_pairs": int(
            (pairs["label"] == 0).sum()
        ),

        "positive_percentage": round(
            float((pairs["label"] == 1).mean() * 100),
            2
        ),

        "negative_percentage": round(
            float((pairs["label"] == 0).mean() * 100),
            2
        ),

        "split_statistics": {}

    }

    for name, df in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df)
    ]:

        statistics["split_statistics"][name] = {

            "pairs": int(len(df)),

            "unique_candidates": int(
                df["candidate_id"].nunique()
            ),

            "positive_pairs": int(
                (df["label"] == 1).sum()
            ),

            "negative_pairs": int(
                (df["label"] == 0).sum()
            )

        }

    return statistics


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("\nSTARTING JD-CV DATASET CONSTRUCTION")

    print("=" * 60)

    # Load data.
    cv_df, jd_df = load_datasets()

    # Generate all pairs.
    pairs = generate_pairs(
        cv_df,
        jd_df
    )

    # Split candidates first.
    train_ids, validation_ids, test_ids = (
        split_candidates(cv_df)
    )

    # Assign all pairs to candidate splits.
    train_df, validation_df, test_df = assign_splits(
        pairs,
        train_ids,
        validation_ids,
        test_ids
    )

    # Validate.
    validate_dataset(
        pairs,
        train_df,
        validation_df,
        test_df,
        train_ids,
        validation_ids,
        test_ids
    )

    # Save complete pairs.
    pairs.to_csv(
        PAIRS_OUTPUT,
        index=False
    )

    # Save individual splits.
    train_df.to_csv(
        TRAIN_OUTPUT,
        index=False
    )

    validation_df.to_csv(
        VAL_OUTPUT,
        index=False
    )

    test_df.to_csv(
        TEST_OUTPUT,
        index=False
    )

    # Generate statistics.
    statistics = generate_statistics(
        pairs,
        train_df,
        validation_df,
        test_df
    )

    with open(STATS_OUTPUT, "w") as file:

        json.dump(
            statistics,
            file,
            indent=4
        )

    print("\n" + "=" * 60)

    print("FINAL DATASET STATISTICS")

    print("=" * 60)

    print(
        json.dumps(
            statistics,
            indent=4
        )
    )

    print("\nSAVED FILES")

    print(PAIRS_OUTPUT)

    print(TRAIN_OUTPUT)

    print(VAL_OUTPUT)

    print(TEST_OUTPUT)

    print(STATS_OUTPUT)

    print("\nJD-CV DATASET CONSTRUCTION COMPLETED")


if __name__ == "__main__":

    main()
