
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from scipy.sparse import save_npz


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
SPLIT_DIR = BASE_DIR / "data" / "splits"

OUTPUT_DIR = BASE_DIR / "outputs" / "c2" / "tfidf"
MODEL_DIR = BASE_DIR / "outputs" / "models" / "c2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CV_PATH = PROCESSED_DIR / "cleaned_resumes.csv"
JD_PATH = PROCESSED_DIR / "cleaned_job_descriptions.csv"

TRAIN_PATH = SPLIT_DIR / "train.csv"
VAL_PATH = SPLIT_DIR / "validation.csv"
TEST_PATH = SPLIT_DIR / "test.csv"

VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"

CV_MATRIX_PATH = OUTPUT_DIR / "cv_tfidf.npz"
JD_MATRIX_PATH = OUTPUT_DIR / "jd_tfidf.npz"

VOCAB_PATH = OUTPUT_DIR / "tfidf_vocabulary.json"
STATS_PATH = OUTPUT_DIR / "tfidf_statistics.json"


# ============================================================
# 2. LOAD DATASETS
# ============================================================

def load_datasets():

    print("\nLOADING DATASETS")

    cv_df = pd.read_csv(CV_PATH)
    jd_df = pd.read_csv(JD_PATH)

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print("CV documents:", len(cv_df))
    print("JD documents:", len(jd_df))

    print("Training pairs:", len(train_df))
    print("Validation pairs:", len(val_df))
    print("Testing pairs:", len(test_df))

    return cv_df, jd_df, train_df, val_df, test_df


# ============================================================
# 3. FIT TF-IDF USING TRAINING DATA ONLY
# ============================================================

def train_tfidf(cv_df, jd_df, train_df):

    print("\nFITTING TF-IDF VECTORIZER")

    # Identify candidates in the training split.
    train_candidate_ids = set(
        train_df["candidate_id"].unique()
    )

    train_cv = cv_df[
        cv_df["candidate_id"].isin(train_candidate_ids)
    ].copy()

    assert len(train_cv) == 210

    # Six job descriptions are part of the known retrieval
    # collection and are available for every split.
    training_corpus = (
        train_cv["raw_text_processed"].fillna("").tolist()
        +
        jd_df["jd_processed"].fillna("").tolist()
    )

    vectorizer = TfidfVectorizer(
        lowercase=False,
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=1,
        max_df=1.0,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float64
    )

    vectorizer.fit(training_corpus)

    print("Training CV documents:", len(train_cv))
    print("Known JD documents:", len(jd_df))
    print("TF-IDF fitting documents:", len(training_corpus))
    print("Vocabulary size:", len(vectorizer.vocabulary_))

    # Save the fitted vectorizer.
    joblib.dump(
        vectorizer,
        VECTORIZER_PATH
    )

    print("[SAVED]", VECTORIZER_PATH)

    return vectorizer, train_cv


# ============================================================
# 4. TRANSFORM ALL CV AND JD DOCUMENTS
# ============================================================

def transform_documents(
    vectorizer,
    cv_df,
    jd_df
):

    print("\nGENERATING TF-IDF DOCUMENT VECTORS")

    cv_matrix = vectorizer.transform(
        cv_df["raw_text_processed"].fillna("")
    )

    jd_matrix = vectorizer.transform(
        jd_df["jd_processed"].fillna("")
    )

    print("CV matrix shape:", cv_matrix.shape)
    print("JD matrix shape:", jd_matrix.shape)

    # Explicit L2 normalization.
    cv_matrix = normalize(
        cv_matrix,
        norm="l2"
    )

    jd_matrix = normalize(
        jd_matrix,
        norm="l2"
    )

    return cv_matrix, jd_matrix


# ============================================================
# 5. SAVE DOCUMENT MATRICES
# ============================================================

def save_document_matrices(
    cv_matrix,
    jd_matrix
):

    save_npz(
        CV_MATRIX_PATH,
        cv_matrix
    )

    save_npz(
        JD_MATRIX_PATH,
        jd_matrix
    )

    print("\nSAVED DOCUMENT MATRICES")

    print(CV_MATRIX_PATH)
    print(JD_MATRIX_PATH)


# ============================================================
# 6. CALCULATE JD-CV COSINE SIMILARITY
# ============================================================

def calculate_pair_similarities(
    pairs_df,
    cv_df,
    jd_df,
    cv_matrix,
    jd_matrix
):

    print("\nCALCULATING JD-CV COSINE SIMILARITIES")

    cv_index = {
        candidate_id: index
        for index, candidate_id in enumerate(
            cv_df["candidate_id"]
        )
    }

    jd_index = {
        jd_id: index
        for index, jd_id in enumerate(
            jd_df["jd_id"]
        )
    }

    candidate_indices = pairs_df[
        "candidate_id"
    ].map(cv_index).to_numpy()

    jd_indices = pairs_df[
        "jd_id"
    ].map(jd_index).to_numpy()

    assert not pd.isna(candidate_indices).any()
    assert not pd.isna(jd_indices).any()

    candidate_indices = candidate_indices.astype(int)
    jd_indices = jd_indices.astype(int)

    # For L2-normalized vectors, dot product = cosine similarity.
    similarities = np.asarray(
        cv_matrix[candidate_indices]
        .multiply(jd_matrix[jd_indices])
        .sum(axis=1)
    ).ravel()

    result = pairs_df[
        [
            "candidate_id",
            "jd_id",
            "candidate_family",
            "jd_family",
            "label"
        ]
    ].copy()

    result["tfidf_cosine_similarity"] = similarities

    assert np.isfinite(similarities).all()

    assert (
        (similarities >= -1e-10)
        &
        (similarities <= 1.0 + 1e-10)
    ).all()

    return result


# ============================================================
# 7. SAVE SPLIT SIMILARITY RESULTS
# ============================================================

def save_split_results(
    similarity_df,
    train_df,
    val_df,
    test_df
):

    print("\nSAVING SPLIT SIMILARITY RESULTS")

    split_map = {
        "train": train_df,
        "validation": val_df,
        "test": test_df
    }

    for split_name, split_df in split_map.items():

        keys = split_df[
            ["candidate_id", "jd_id"]
        ]

        result = similarity_df.merge(
            keys,
            on=["candidate_id", "jd_id"],
            how="inner",
            validate="one_to_one"
        )

        output_path = (
            OUTPUT_DIR / f"{split_name}_similarities.csv"
        )

        result.to_csv(
            output_path,
            index=False
        )

        print(
            f"[SAVED] {output_path} "
            f"| Rows: {len(result)}"
        )


# ============================================================
# 8. SAVE VOCABULARY
# ============================================================

def save_vocabulary(vectorizer):

    vocabulary = vectorizer.get_feature_names_out()

    vocabulary_data = {
        "vocabulary_size": int(len(vocabulary)),
        "terms": vocabulary.tolist()
    }

    with open(
        VOCAB_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            vocabulary_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("[SAVED]", VOCAB_PATH)


# ============================================================
# 9. GENERATE TF-IDF STATISTICS
# ============================================================

def generate_statistics(
    vectorizer,
    cv_df,
    jd_df,
    train_cv,
    cv_matrix,
    jd_matrix,
    similarity_df
):

    similarities = similarity_df[
        "tfidf_cosine_similarity"
    ]

    statistics = {

        "method": "TF-IDF",

        "random_seed": SEED,

        "configuration": {

            "ngram_range": [1, 2],

            "min_df": 1,

            "max_df": 1.0,

            "sublinear_tf": True,

            "normalization": "L2",

            "tokenization": "Whitespace tokenization of preprocessed text"

        },

        "training": {

            "training_cv_documents": int(len(train_cv)),

            "known_jd_documents": int(len(jd_df)),

            "total_fitting_documents": int(
                len(train_cv) + len(jd_df)
            )

        },

        "representation": {

            "vocabulary_size": int(
                len(vectorizer.vocabulary_)
            ),

            "cv_matrix_shape": list(cv_matrix.shape),

            "jd_matrix_shape": list(jd_matrix.shape),

            "cv_matrix_nonzero": int(
                cv_matrix.nnz
            ),

            "jd_matrix_nonzero": int(
                jd_matrix.nnz
            )

        },

        "similarity": {

            "total_pairs": int(len(similarities)),

            "mean": float(similarities.mean()),

            "std": float(similarities.std()),

            "minimum": float(similarities.min()),

            "maximum": float(similarities.max())

        }

    }

    return statistics


# ============================================================
# 10. MAIN PIPELINE
# ============================================================

def main():

    print("\nSTARTING TF-IDF BASELINE")

    print("=" * 60)

    # Load data.
    cv_df, jd_df, train_df, val_df, test_df = (
        load_datasets()
    )

    # Fit using training candidates and known JDs.
    vectorizer, train_cv = train_tfidf(
        cv_df,
        jd_df,
        train_df
    )

    # Transform all documents.
    cv_matrix, jd_matrix = transform_documents(
        vectorizer,
        cv_df,
        jd_df
    )

    # Save matrices.
    save_document_matrices(
        cv_matrix,
        jd_matrix
    )

    # Calculate pair similarities.
    all_pairs = pd.concat(
        [train_df, val_df, test_df],
        ignore_index=True
    )

    similarity_df = calculate_pair_similarities(
        all_pairs,
        cv_df,
        jd_df,
        cv_matrix,
        jd_matrix
    )

    # Save split results.
    save_split_results(
        similarity_df,
        train_df,
        val_df,
        test_df
    )

    # Save vocabulary.
    save_vocabulary(vectorizer)

    # Generate statistics.
    statistics = generate_statistics(
        vectorizer,
        cv_df,
        jd_df,
        train_cv,
        cv_matrix,
        jd_matrix,
        similarity_df
    )

    with open(
        STATS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            statistics,
            file,
            indent=4
        )

    # Final validation.
    assert cv_matrix.shape[0] == 300
    assert jd_matrix.shape[0] == 6

    assert len(similarity_df) == 1800

    assert len(vectorizer.vocabulary_) > 0

    print("\n" + "=" * 60)

    print("TF-IDF BASELINE COMPLETED")

    print("=" * 60)

    print("\nVOCABULARY SIZE:")
    print(len(vectorizer.vocabulary_))

    print("\nCV MATRIX:")
    print(cv_matrix.shape)

    print("\nJD MATRIX:")
    print(jd_matrix.shape)

    print("\nSIMILARITY STATISTICS:")
    print(
        json.dumps(
            statistics["similarity"],
            indent=4
        )
    )

    print("\nALL TF-IDF VALIDATIONS PASSED")


if __name__ == "__main__":

    main()
