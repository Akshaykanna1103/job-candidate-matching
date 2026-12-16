
import re
import json
import nltk
import pandas as pd

from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs" / "c1"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CV_INPUT = RAW_DIR / "resumes.csv"
JD_INPUT = RAW_DIR / "job_descriptions.csv"

CV_OUTPUT = PROCESSED_DIR / "cleaned_resumes.csv"
JD_OUTPUT = PROCESSED_DIR / "cleaned_job_descriptions.csv"

STATS_OUTPUT = OUTPUT_DIR / "preprocessing_statistics.json"


# ============================================================
# 2. DOWNLOAD NLTK RESOURCES
# ============================================================

def setup_nltk():

    resources = [
        "wordnet",
        "omw-1.4",
        "stopwords"
    ]

    for resource in resources:
        nltk.download(resource, quiet=True)

    print("[INFO] NLTK resources ready.")


# ============================================================
# 3. INITIALIZE NLP COMPONENTS
# ============================================================

setup_nltk()

lemmatizer = WordNetLemmatizer()

english_stopwords = set(stopwords.words("english"))

# Preserve negation because it can change meaning.
preserve_words = {
    "no",
    "not",
    "never",
    "nor",
    "neither",
    "cannot"
}

english_stopwords -= preserve_words

# Preserve common technical expressions.
tokenizer = RegexpTokenizer(
    r"\.NET|C\+\+|C#|Node\.js|scikit-learn|"
    r"[a-zA-Z]+(?:'[a-zA-Z]+)?|"
    r"\d+(?:\.\d+)?"
)


# ============================================================
# 4. TEXT CLEANING
# ============================================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # Convert HTML entities and remove HTML tags.
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs.
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Remove email addresses.
    text = re.sub(
        r"\S+@\S+\.\S+",
        " ",
        text
    )

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text)

    # Lowercase normalization.
    text = text.lower()

    return text.strip()


# ============================================================
# 5. TOKENIZATION
# ============================================================

def tokenize_text(text):

    if not text:
        return []

    tokens = tokenizer.tokenize(text)

    return tokens


# ============================================================
# 6. STOPWORD REMOVAL
# ============================================================

def remove_stopwords(tokens):

    filtered_tokens = [
        token
        for token in tokens
        if token not in english_stopwords
    ]

    return filtered_tokens


# ============================================================
# 7. LEMMATIZATION
# ============================================================

def lemmatize_tokens(tokens):

    lemmatized = [
        lemmatizer.lemmatize(token)
        for token in tokens
    ]

    return lemmatized


# ============================================================
# 8. COMPLETE PREPROCESSING PIPELINE
# ============================================================

def preprocess_text(text):

    # Step 1: Cleaning
    cleaned = clean_text(text)

    # Step 2: Tokenization
    tokens = tokenize_text(cleaned)

    # Step 3: Stopword removal
    filtered_tokens = remove_stopwords(tokens)

    # Step 4: Lemmatization
    lemmatized_tokens = lemmatize_tokens(
        filtered_tokens
    )

    return {
        "cleaned_text": cleaned,
        "tokens": tokens,
        "filtered_tokens": filtered_tokens,
        "lemmatized_tokens": lemmatized_tokens,
        "processed_text": " ".join(lemmatized_tokens)
    }


# ============================================================
# 9. CV SECTION PREPROCESSING
# ============================================================

def preprocess_cv_dataset(cv_df):

    text_columns = [
        "raw_text",
        "summary",
        "experience_text",
        "projects",
        "skills",
        "education"
    ]

    for column in text_columns:

        results = cv_df[column].apply(
            preprocess_text
        )

        cv_df[f"{column}_cleaned"] = results.apply(
            lambda x: x["cleaned_text"]
        )

        cv_df[f"{column}_tokens"] = results.apply(
            lambda x: " ".join(x["tokens"])
        )

        cv_df[f"{column}_processed"] = results.apply(
            lambda x: x["processed_text"]
        )

    return cv_df


# ============================================================
# 10. JOB DESCRIPTION PREPROCESSING
# ============================================================

def preprocess_jd_dataset(jd_df):

    results = jd_df["jd_text"].apply(
        preprocess_text
    )

    jd_df["jd_cleaned"] = results.apply(
        lambda x: x["cleaned_text"]
    )

    jd_df["jd_tokens"] = results.apply(
        lambda x: " ".join(x["tokens"])
    )

    jd_df["jd_filtered_tokens"] = results.apply(
        lambda x: " ".join(x["filtered_tokens"])
    )

    jd_df["jd_processed"] = results.apply(
        lambda x: x["processed_text"]
    )

    return jd_df


# ============================================================
# 11. VOCABULARY STATISTICS
# ============================================================

def calculate_vocabulary(cv_df, jd_df):

    cv_tokens = []

    jd_tokens = []

    for text in cv_df["raw_text_processed"]:
        cv_tokens.extend(text.split())

    for text in jd_df["jd_processed"]:
        jd_tokens.extend(text.split())

    cv_vocabulary = set(cv_tokens)

    jd_vocabulary = set(jd_tokens)

    combined_vocabulary = cv_vocabulary.union(
        jd_vocabulary
    )

    statistics = {

        "total_cv_documents": int(len(cv_df)),

        "total_jd_documents": int(len(jd_df)),

        "total_documents": int(
            len(cv_df) + len(jd_df)
        ),

        "cv_total_tokens": int(len(cv_tokens)),

        "jd_total_tokens": int(len(jd_tokens)),

        "cv_vocabulary_size": int(
            len(cv_vocabulary)
        ),

        "jd_vocabulary_size": int(
            len(jd_vocabulary)
        ),

        "combined_vocabulary_size": int(
            len(combined_vocabulary)
        ),

        "unique_cv_tokens": sorted(cv_vocabulary),

        "unique_jd_tokens": sorted(jd_vocabulary),

        "seed": SEED
    }

    return statistics


# ============================================================
# 12. VALIDATION
# ============================================================

def validate_preprocessing(cv_df, jd_df):

    print("\n" + "=" * 60)
    print("PREPROCESSING VALIDATION")
    print("=" * 60)

    assert len(cv_df) == 300

    assert len(jd_df) == 6

    assert cv_df["candidate_id"].is_unique

    assert cv_df["raw_text_processed"].notna().all()

    assert jd_df["jd_processed"].notna().all()

    assert cv_df["raw_text_processed"].str.len().gt(0).all()

    assert jd_df["jd_processed"].str.len().gt(0).all()

    assert cv_df["skills_processed"].str.len().gt(0).all()

    print("[PASS] CV count preserved")

    print("[PASS] JD count preserved")

    print("[PASS] Candidate IDs remain unique")

    print("[PASS] CV processed text is non-empty")

    print("[PASS] JD processed text is non-empty")

    print("[PASS] Skill sections preserved")

    print("\nALL PREPROCESSING VALIDATIONS PASSED")


# ============================================================
# 13. MAIN PIPELINE
# ============================================================

def main():

    print("\nSTARTING NLP PREPROCESSING")

    print("=" * 60)

    # Load raw datasets.
    cv_df = pd.read_csv(CV_INPUT)

    jd_df = pd.read_csv(JD_INPUT)

    print("\nLoaded CV dataset:", cv_df.shape)

    print("Loaded JD dataset:", jd_df.shape)

    # Keep copies for before/after comparison.
    original_cv = cv_df.copy()

    original_jd = jd_df.copy()

    # Preprocess CV data.
    print("\nPreprocessing CV documents...")

    cv_df = preprocess_cv_dataset(cv_df)

    # Preprocess JD data.
    print("Preprocessing job descriptions...")

    jd_df = preprocess_jd_dataset(jd_df)

    # Validate results.
    validate_preprocessing(cv_df, jd_df)

    # Save processed datasets.
    cv_df.to_csv(
        CV_OUTPUT,
        index=False
    )

    jd_df.to_csv(
        JD_OUTPUT,
        index=False
    )

    # Calculate statistics.
    statistics = calculate_vocabulary(
        cv_df,
        jd_df
    )

    with open(STATS_OUTPUT, "w") as file:

        json.dump(
            statistics,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # BEFORE AND AFTER EXAMPLE
    # --------------------------------------------------------

    print("\n" + "=" * 60)

    print("BEFORE AND AFTER PREPROCESSING")

    print("=" * 60)

    print("\nOriginal CV text:\n")

    print(
        original_cv.loc[0, "raw_text"]
    )

    print("\nProcessed CV text:\n")

    print(
        cv_df.loc[0, "raw_text_processed"]
    )

    print("\nOriginal JD text:\n")

    print(
        original_jd.loc[0, "jd_text"]
    )

    print("\nProcessed JD text:\n")

    print(
        jd_df.loc[0, "jd_processed"]
    )

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    print("\n" + "=" * 60)

    print("VOCABULARY STATISTICS")

    print("=" * 60)

    print(
        json.dumps(
            {
                key: value
                for key, value in statistics.items()
                if not key.startswith("unique_")
            },
            indent=4
        )
    )

    print("\nSaved files:")

    print(CV_OUTPUT)

    print(JD_OUTPUT)

    print(STATS_OUTPUT)

    print("\nNLP PREPROCESSING COMPLETED SUCCESSFULLY")


# ============================================================
# 14. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
