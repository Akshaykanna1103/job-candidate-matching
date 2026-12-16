
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data/splits"
MODEL_DIR = ROOT_DIR / "outputs/models/c2/word2vec"
OUTPUT_DIR = ROOT_DIR / "outputs/c2/word2vec_pooling"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

EXPERIMENTS = [
    "cbow_dim100_window5",
    "cbow_dim100_window10",
    "cbow_dim200_window5",
    "cbow_dim200_window10",
    "skipgram_dim100_window5",
    "skipgram_dim100_window10",
    "skipgram_dim200_window5",
    "skipgram_dim200_window10",
]

SEED = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_split_data():

    split_data = {}

    for split in SPLITS:

        path = DATA_DIR / f"{split}.csv"

        if not path.exists():
            raise FileNotFoundError(f"Missing dataset: {path}")

        df = pd.read_csv(path)

        required_columns = [
            "candidate_id",
            "jd_id",
            "label",
            "raw_text_processed",
            "jd_processed",
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns in {split}.csv: {missing}"
            )

        split_data[split] = df

        print(
            f"{split.capitalize()} dataset loaded: "
            f"{len(df)} pairs"
        )

    return split_data


# --------------------------------------------------
# 3. BUILD TF-IDF WEIGHTS
# --------------------------------------------------

def build_idf_weights(train_df):

    # One CV per candidate.
    train_cvs = (
        train_df[["candidate_id", "raw_text_processed"]]
        .drop_duplicates(subset=["candidate_id"])
    )

    vectorizer = TfidfVectorizer(
        lowercase=False,
        tokenizer=str.split,
        token_pattern=None,
        preprocessor=None,
        ngram_range=(1, 1),
        min_df=1,
        max_df=1.0,
    )

    vectorizer.fit(
        train_cvs["raw_text_processed"].fillna("")
    )

    idf_weights = dict(
        zip(
            vectorizer.get_feature_names_out(),
            vectorizer.idf_,
        )
    )

    print(f"\nTF-IDF IDF vocabulary size: {len(idf_weights)}")

    return idf_weights


# --------------------------------------------------
# 4. WORD2VEC DOCUMENT POOLING
# --------------------------------------------------

def mean_pooling(tokens, model):

    vectors = []
    oov_count = 0

    for token in tokens:

        if token in model.wv:
            vectors.append(model.wv[token])
        else:
            oov_count += 1

    if not vectors:
        return np.zeros(model.vector_size), oov_count, 0

    document_vector = np.mean(vectors, axis=0)

    return document_vector, oov_count, len(vectors)


def tfidf_weighted_pooling(tokens, model, idf_weights):

    weighted_vectors = []
    weights = []
    oov_count = 0

    for token in tokens:

        if token not in model.wv:
            oov_count += 1
            continue

        # Use the IDF weight learned from training CV documents.
        weight = idf_weights.get(token, 1.0)

        weighted_vectors.append(model.wv[token] * weight)
        weights.append(weight)

    if not weighted_vectors or sum(weights) == 0:
        return np.zeros(model.vector_size), oov_count, 0

    document_vector = (
        np.sum(weighted_vectors, axis=0) / np.sum(weights)
    )

    return document_vector, oov_count, len(weighted_vectors)


# --------------------------------------------------
# 5. BUILD DOCUMENT VECTORS
# --------------------------------------------------

def build_document_vectors(
    documents,
    model,
    idf_weights,
    pooling_method,
):

    vectors = {}
    document_statistics = []

    for document_id, text in documents:

        tokens = str(text).split() if pd.notna(text) else []

        if pooling_method == "mean":

            vector, oov_count, known_count = mean_pooling(
                tokens, model
            )

        elif pooling_method == "tfidf_weighted":

            vector, oov_count, known_count = tfidf_weighted_pooling(
                tokens, model, idf_weights
            )

        else:
            raise ValueError("Unknown pooling method.")

        vectors[document_id] = vector

        document_statistics.append({
            "document_id": document_id,
            "total_tokens": len(tokens),
            "known_tokens": known_count,
            "oov_tokens": oov_count,
            "oov_rate": (
                oov_count / len(tokens)
                if tokens else 0
            ),
            "zero_vector": int(
                np.linalg.norm(vector) == 0
            ),
        })

    return vectors, document_statistics


# --------------------------------------------------
# 6. CALCULATE COSINE SIMILARITY
# --------------------------------------------------

def calculate_pair_similarities(
    df,
    cv_vectors,
    jd_vectors,
):

    results = []

    for row in df.itertuples(index=False):

        cv_vector = cv_vectors[row.candidate_id]
        jd_vector = jd_vectors[row.jd_id]

        if (
            np.linalg.norm(cv_vector) == 0
            or np.linalg.norm(jd_vector) == 0
        ):
            similarity = 0.0

        else:

            similarity = cosine_similarity(
                cv_vector.reshape(1, -1),
                jd_vector.reshape(1, -1),
            )[0][0]

        results.append({
            "candidate_id": row.candidate_id,
            "jd_id": row.jd_id,
            "label": row.label,
            "similarity": float(similarity),
        })

    return pd.DataFrame(results)


# --------------------------------------------------
# 7. RUN ONE EXPERIMENT
# --------------------------------------------------

def run_experiment(
    experiment_name,
    split_data,
    idf_weights,
):

    model_path = MODEL_DIR / f"{experiment_name}.model"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Word2Vec model not found: {model_path}"
        )

    print("\n" + "=" * 70)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 70)

    model = Word2Vec.load(str(model_path))

    experiment_output = OUTPUT_DIR / experiment_name
    experiment_output.mkdir(parents=True, exist_ok=True)

    for pooling_method in ["mean", "tfidf_weighted"]:

        print(f"\nPooling method: {pooling_method}")

        for split, df in split_data.items():

            start_time = time.time()

            # Unique CV documents in this split.
            unique_cvs = (
                df[["candidate_id", "raw_text_processed"]]
                .drop_duplicates(subset=["candidate_id"])
            )

            # Unique JD documents in this split.
            unique_jds = (
                df[["jd_id", "jd_processed"]]
                .drop_duplicates(subset=["jd_id"])
            )

            cv_vectors, cv_stats = build_document_vectors(
                zip(
                    unique_cvs["candidate_id"],
                    unique_cvs["raw_text_processed"],
                ),
                model,
                idf_weights,
                pooling_method,
            )

            jd_vectors, jd_stats = build_document_vectors(
                zip(
                    unique_jds["jd_id"],
                    unique_jds["jd_processed"],
                ),
                model,
                idf_weights,
                pooling_method,
            )

            similarities = calculate_pair_similarities(
                df,
                cv_vectors,
                jd_vectors,
            )

            # Save similarity results.
            output_path = (
                experiment_output
                / f"{pooling_method}_{split}_similarities.csv"
            )

            similarities.to_csv(output_path, index=False)

            # Save OOV and vector statistics.
            stats = {
                "experiment": experiment_name,
                "pooling_method": pooling_method,
                "split": split,
                "cv_documents": cv_stats,
                "jd_documents": jd_stats,
            }

            stats_path = (
                experiment_output
                / f"{pooling_method}_{split}_statistics.json"
            )

            with open(stats_path, "w") as file:
                json.dump(stats, file, indent=4)

            elapsed = time.time() - start_time

            print(
                f"{split}: {len(similarities)} pairs | "
                f"Mean similarity: "
                f"{similarities['similarity'].mean():.4f} | "
                f"Time: {elapsed:.3f}s"
            )


# --------------------------------------------------
# 8. MAIN
# --------------------------------------------------

def main():

    print("Loading train, validation and test datasets...")

    split_data = load_split_data()

    print("\nBuilding IDF weights from training CVs...")

    idf_weights = build_idf_weights(
        split_data["train"]
    )

    experiment_summary = []

    for experiment in EXPERIMENTS:

        start_time = time.time()

        run_experiment(
            experiment,
            split_data,
            idf_weights,
        )

        experiment_summary.append({
            "experiment": experiment,
            "execution_time_seconds": round(
                time.time() - start_time, 4
            ),
        })

    summary_df = pd.DataFrame(experiment_summary)

    summary_df.to_csv(
        OUTPUT_DIR / "experiment_execution_summary.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("WORD2VEC POOLING COMPLETED")
    print("=" * 70)

    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
