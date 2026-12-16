
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data/processed/c7"
OUTPUT_DIR = ROOT_DIR / "outputs/c7/features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_FILES = {
    "train": DATA_DIR / "feedback_train.csv",
    "validation": DATA_DIR / "feedback_validation.csv",
    "test": DATA_DIR / "feedback_test.csv"
}

# Word2Vec configuration
VECTOR_SIZE = 100
WINDOW = 5
MIN_COUNT = 1
EPOCHS = 30
SG = 1  # Skip-gram


# ============================================================
# LOAD DATA
# ============================================================

def load_splits():

    datasets = {}

    for split_name, file_path in SPLIT_FILES.items():

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing dataset: {file_path}"
            )

        df = pd.read_csv(file_path)

        required_columns = {
            "processed_text",
            "label"
        }

        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"{split_name} is missing columns: {missing}"
            )

        datasets[split_name] = df

        print(
            f"{split_name}: {len(df)} records loaded"
        )

    return datasets


# ============================================================
# SAVE FEATURE ARRAYS
# ============================================================

def save_feature_set(name, datasets, feature_matrices):

    feature_dir = OUTPUT_DIR / name
    feature_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ["train", "validation", "test"]:

        X = feature_matrices[split_name]

        y = datasets[split_name]["label"].to_numpy(
            dtype=np.int64
        )

        np.save(
            feature_dir / f"X_{split_name}.npy",
            X
        )

        np.save(
            feature_dir / f"y_{split_name}.npy",
            y
        )

        print(
            f"{name} | {split_name}: "
            f"X={X.shape}, y={y.shape}"
        )


# ============================================================
# TF-IDF FEATURES
# ============================================================

def build_tfidf_features(datasets):

    print("\n========== TF-IDF FEATURES ==========")

    vectorizer = TfidfVectorizer(
        lowercase=False,
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        norm="l2"
    )

    # Fit ONLY on training data.
    X_train = vectorizer.fit_transform(
        datasets["train"]["processed_text"].fillna("")
    )

    # Transform validation and test using training vocabulary.
    X_validation = vectorizer.transform(
        datasets["validation"]["processed_text"].fillna("")
    )

    X_test = vectorizer.transform(
        datasets["test"]["processed_text"].fillna("")
    )

    matrices = {
        "train": X_train.toarray().astype(np.float32),
        "validation": X_validation.toarray().astype(np.float32),
        "test": X_test.toarray().astype(np.float32)
    }

    joblib.dump(
        vectorizer,
        OUTPUT_DIR / "tfidf_vectorizer.joblib"
    )

    metadata = {
        "representation": "TF-IDF",
        "vocabulary_size": len(vectorizer.vocabulary_),
        "ngram_range": [1, 2],
        "fit_on": "training data only"
    }

    with open(OUTPUT_DIR / "tfidf_metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    save_feature_set(
        "tfidf",
        datasets,
        matrices
    )

    return matrices


# ============================================================
# TRAIN WORD2VEC
# ============================================================

def train_word2vec(datasets):

    print("\n========== WORD2VEC TRAINING ==========")

    sentences = [
        text.split()
        for text in datasets["train"]["processed_text"].fillna("")
        if text.strip()
    ]

    model = Word2Vec(
        sentences=sentences,
        vector_size=VECTOR_SIZE,
        window=WINDOW,
        min_count=MIN_COUNT,
        sg=SG,
        workers=1,
        seed=RANDOM_STATE,
        epochs=EPOCHS
    )

    model.save(
        str(OUTPUT_DIR / "word2vec_skipgram.model")
    )

    print("Training sentences:", len(sentences))
    print("Vocabulary size:", len(model.wv))
    print("Vector dimension:", model.vector_size)

    return model


# ============================================================
# MEAN WORD2VEC POOLING
# ============================================================

def mean_pooling(text, model):

    tokens = text.split()

    vectors = [
        model.wv[token]
        for token in tokens
        if token in model.wv
    ]

    if not vectors:
        return np.zeros(
            VECTOR_SIZE,
            dtype=np.float32
        )

    return np.mean(
        vectors,
        axis=0
    ).astype(np.float32)


# ============================================================
# TF-IDF WEIGHTED WORD2VEC POOLING
# ============================================================

def weighted_mean_pooling(text, tfidf_row, vectorizer, model):

    tokens = text.split()

    vocabulary = vectorizer.vocabulary_

    weighted_vectors = []
    weights = []

    for token in tokens:

        if token not in model.wv:
            continue

        token_index = vocabulary.get(token)

        if token_index is None:
            continue

        weight = float(
            tfidf_row[0, token_index]
        )

        if weight <= 0:
            continue

        weighted_vectors.append(
            model.wv[token]
        )

        weights.append(weight)

    if not weighted_vectors:
        return np.zeros(
            VECTOR_SIZE,
            dtype=np.float32
        )

    weighted_vectors = np.asarray(
        weighted_vectors,
        dtype=np.float32
    )

    weights = np.asarray(
        weights,
        dtype=np.float32
    )

    result = np.average(
        weighted_vectors,
        axis=0,
        weights=weights
    )

    return result.astype(np.float32)


# ============================================================
# GENERATE WORD2VEC FEATURES
# ============================================================

def build_word2vec_features(datasets, model, vectorizer):

    print("\n========== WORD2VEC POOLING ==========")

    mean_matrices = {}
    weighted_matrices = {}

    for split_name, df in datasets.items():

        texts = df["processed_text"].fillna("").tolist()

        tfidf_matrix = vectorizer.transform(texts)

        mean_vectors = []
        weighted_vectors = []

        for index, text in enumerate(texts):

            mean_vector = mean_pooling(
                text,
                model
            )

            weighted_vector = weighted_mean_pooling(
                text,
                tfidf_matrix[index],
                vectorizer,
                model
            )

            mean_vectors.append(mean_vector)
            weighted_vectors.append(weighted_vector)

        mean_matrices[split_name] = np.asarray(
            mean_vectors,
            dtype=np.float32
        )

        weighted_matrices[split_name] = np.asarray(
            weighted_vectors,
            dtype=np.float32
        )

    save_feature_set(
        "word2vec_mean",
        datasets,
        mean_matrices
    )

    save_feature_set(
        "word2vec_tfidf_weighted",
        datasets,
        weighted_matrices
    )

    return mean_matrices, weighted_matrices


# ============================================================
# FEATURE VALIDATION
# ============================================================

def validate_features(datasets, feature_sets):

    print("\n========== FEATURE VALIDATION ==========")

    for feature_name, matrices in feature_sets.items():

        train_shape = matrices["train"].shape

        assert train_shape[0] == len(datasets["train"])

        for split_name in ["validation", "test"]:

            assert (
                matrices[split_name].shape[0]
                == len(datasets[split_name])
            )

            assert (
                matrices[split_name].shape[1]
                == train_shape[1]
            )

        for split_name, matrix in matrices.items():

            assert np.isfinite(matrix).all(), (
                f"Non-finite values in {feature_name}/{split_name}"
            )

        print(
            f"{feature_name}: "
            f"consistent dimensions across all splits"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========== C7 FEATURE ENGINEERING ==========")

    datasets = load_splits()

    # Build TF-IDF.
    tfidf_matrices = build_tfidf_features(datasets)

    # Train Word2Vec on training feedback only.
    word2vec_model = train_word2vec(datasets)

    # Build Word2Vec representations.
    mean_matrices, weighted_matrices = build_word2vec_features(
        datasets,
        word2vec_model,
        joblib.load(OUTPUT_DIR / "tfidf_vectorizer.joblib")
    )

    feature_sets = {
        "tfidf": tfidf_matrices,
        "word2vec_mean": mean_matrices,
        "word2vec_tfidf_weighted": weighted_matrices
    }

    validate_features(
        datasets,
        feature_sets
    )

    summary = {
        "feature_representations": {},
        "word2vec_configuration": {
            "architecture": "Skip-gram",
            "vector_size": VECTOR_SIZE,
            "window": WINDOW,
            "min_count": MIN_COUNT,
            "epochs": EPOCHS,
            "seed": RANDOM_STATE
        },
        "training_data_only": True
    }

    for name, matrices in feature_sets.items():

        summary["feature_representations"][name] = {
            split: list(matrix.shape)
            for split, matrix in matrices.items()
        }

    with open(OUTPUT_DIR / "feature_summary.json", "w") as file:
        json.dump(summary, file, indent=4)

    print("\nFeature engineering completed successfully.")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
