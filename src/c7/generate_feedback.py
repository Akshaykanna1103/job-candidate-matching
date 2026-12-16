
import json
import random
from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TOTAL_SAMPLES = 400
SAMPLES_PER_CLASS = TOTAL_SAMPLES // 2

random.seed(RANDOM_STATE)

ROOT_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT_DIR / "outputs/c7"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "feedback_dataset.csv"
STATISTICS_FILE = OUTPUT_DIR / "feedback_statistics.json"


# ============================================================
# FEEDBACK COMPONENTS
# ============================================================

positive_openings = [
    "The candidate demonstrated",
    "The applicant showed",
    "The interview revealed",
    "The candidate consistently displayed",
    "The applicant provided evidence of",
    "Overall, the candidate demonstrated",
    "The technical discussion highlighted",
    "The candidate successfully demonstrated"
]

negative_openings = [
    "The candidate demonstrated",
    "The applicant showed",
    "The interview revealed",
    "The candidate consistently displayed",
    "The applicant provided evidence of",
    "Overall, the candidate demonstrated",
    "The technical discussion highlighted",
    "The candidate struggled to demonstrate"
]

positive_strengths = [
    "strong technical knowledge",
    "excellent problem-solving ability",
    "solid Python and SQL skills",
    "good understanding of machine learning",
    "strong analytical thinking",
    "clear communication skills",
    "practical project experience",
    "excellent understanding of data structures",
    "strong software development fundamentals",
    "good knowledge of cloud technologies",
    "effective teamwork and collaboration",
    "excellent debugging skills",
    "strong database management knowledge",
    "good understanding of NLP concepts",
    "relevant industry experience"
]

negative_weaknesses = [
    "limited technical knowledge",
    "weak problem-solving ability",
    "insufficient Python and SQL skills",
    "poor understanding of machine learning",
    "limited analytical thinking",
    "unclear communication skills",
    "insufficient practical project experience",
    "weak understanding of data structures",
    "poor software development fundamentals",
    "limited knowledge of cloud technologies",
    "difficulty working collaboratively",
    "weak debugging skills",
    "limited database management knowledge",
    "poor understanding of NLP concepts",
    "insufficient relevant industry experience"
]

positive_outcomes = [
    "and appears suitable for the role",
    "and meets the major job requirements",
    "and is recommended for the next interview round",
    "and demonstrated strong potential",
    "and would be a valuable addition to the team",
    "and is worth considering for shortlisting",
    "and successfully addressed the technical questions",
    "and aligns well with the position requirements"
]

negative_outcomes = [
    "and does not meet the role requirements",
    "and is not suitable for the current position",
    "and requires significant technical improvement",
    "and should not be shortlisted at this stage",
    "and could not satisfactorily answer technical questions",
    "and lacks the experience required for this position",
    "and needs further development before consideration",
    "and is not recommended for the next interview round"
]

positive_negations = [
    "Although the candidate initially struggled, they eventually solved the problem.",
    "The applicant did not have extensive experience, but demonstrated strong practical skills.",
    "The candidate was not familiar with every tool, yet showed excellent learning ability.",
    "Despite limited industry exposure, the candidate performed very well technically.",
    "The applicant did not give up when faced with a difficult problem."
]

negative_negations = [
    "The candidate was not able to explain the project architecture clearly.",
    "Although technically experienced, the applicant could not solve basic problems.",
    "The candidate did not demonstrate sufficient knowledge of Python.",
    "The applicant was not confident when explaining technical decisions.",
    "Despite several attempts, the candidate could not identify the source of the error."
]

positive_contexts = [
    "The candidate explained previous projects clearly.",
    "The applicant provided practical examples during the interview.",
    "The candidate demonstrated confidence while discussing technical concepts.",
    "The applicant showed enthusiasm for continuous learning.",
    "The candidate connected theoretical knowledge with practical applications."
]

negative_contexts = [
    "The candidate struggled during the practical assessment.",
    "The applicant could not explain previous project contributions.",
    "The candidate lacked confidence while discussing technical concepts.",
    "The applicant showed limited preparation for the interview.",
    "The candidate struggled to connect theoretical knowledge with practical applications."
]


# ============================================================
# FEEDBACK GENERATION
# ============================================================

def generate_positive_feedback():

    templates = [
        lambda: (
            f"{random.choice(positive_openings)} "
            f"{random.choice(positive_strengths)} "
            f"{random.choice(positive_outcomes)}."
        ),

        lambda: (
            f"{random.choice(positive_contexts)} "
            f"{random.choice(positive_strengths)}. "
            f"{random.choice(positive_outcomes)}."
        ),

        lambda: (
            f"{random.choice(positive_negations)} "
            f"{random.choice(positive_outcomes)}."
        ),

        lambda: (
            f"{random.choice(positive_openings)} "
            f"{random.choice(positive_strengths)}. "
            f"{random.choice(positive_contexts)} "
            f"{random.choice(positive_outcomes)}."
        )
    ]

    return random.choice(templates)()


def generate_negative_feedback():

    templates = [
        lambda: (
            f"{random.choice(negative_openings)} "
            f"{random.choice(negative_weaknesses)} "
            f"{random.choice(negative_outcomes)}."
        ),

        lambda: (
            f"{random.choice(negative_contexts)} "
            f"{random.choice(negative_weaknesses)}. "
            f"{random.choice(negative_outcomes)}."
        ),

        lambda: (
            f"{random.choice(negative_negations)} "
            f"{random.choice(negative_outcomes)}."
        ),

        lambda: (
            f"{random.choice(negative_openings)} "
            f"{random.choice(negative_weaknesses)}. "
            f"{random.choice(negative_contexts)} "
            f"{random.choice(negative_outcomes)}."
        )
    ]

    return random.choice(templates)()


# ============================================================
# CREATE DATASET
# ============================================================

def generate_dataset():

    records = []

    for index in range(SAMPLES_PER_CLASS):

        records.append({
            "feedback_id": f"FB_POS_{index + 1:03d}",
            "feedback_text": generate_positive_feedback(),
            "sentiment": "positive",
            "label": 1
        })

        records.append({
            "feedback_id": f"FB_NEG_{index + 1:03d}",
            "feedback_text": generate_negative_feedback(),
            "sentiment": "negative",
            "label": 0
        })

    df = pd.DataFrame(records)

    # Shuffle records reproducibly.
    df = df.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    # Assign unique record identifiers after shuffling.
    df["feedback_id"] = [
        f"FB_{index + 1:04d}"
        for index in range(len(df))
    ]

    return df


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset(df):

    assert len(df) == TOTAL_SAMPLES

    assert df["feedback_id"].is_unique

    assert df["feedback_text"].notna().all()

    assert df["feedback_text"].str.strip().ne("").all()

    assert set(df["label"].unique()) == {0, 1}

    assert df["label"].value_counts().to_dict() == {
        1: SAMPLES_PER_CLASS,
        0: SAMPLES_PER_CLASS
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========== GENERATING FEEDBACK DATASET ==========")

    df = generate_dataset()

    validate_dataset(df)

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    class_distribution = (
        df["sentiment"]
        .value_counts()
        .to_dict()
    )

    statistics = {
        "total_samples": int(len(df)),
        "positive_samples": int((df["label"] == 1).sum()),
        "negative_samples": int((df["label"] == 0).sum()),
        "class_distribution": class_distribution,
        "average_feedback_words": float(
            df["feedback_text"].str.split().str.len().mean()
        ),
        "unique_feedback_texts": int(
            df["feedback_text"].nunique()
        ),
        "duplicate_feedback_texts": int(
            df["feedback_text"].duplicated().sum()
        ),
        "random_state": RANDOM_STATE,
        "dataset_type": "Synthetic recruiter feedback"
    }

    with open(STATISTICS_FILE, "w") as file:
        json.dump(statistics, file, indent=4)

    print("\n========== DATASET INFORMATION ==========")

    print("Total samples:", len(df))

    print("\nClass distribution:")
    print(df["sentiment"].value_counts())

    print("\nUnique feedback texts:", df["feedback_text"].nunique())

    print(
        "Duplicate feedback texts:",
        df["feedback_text"].duplicated().sum()
    )

    print(
        "Average words per feedback:",
        round(statistics["average_feedback_words"], 2)
    )

    print("\nSample feedback records:")
    print(
        df[["feedback_text", "sentiment", "label"]]
        .head(10)
        .to_string(index=False)
    )

    print("\nDataset saved:", OUTPUT_FILE)
    print("Statistics saved:", STATISTICS_FILE)

    print("\nC7 feedback generation completed successfully.")


if __name__ == "__main__":
    main()
