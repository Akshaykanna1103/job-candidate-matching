
from pathlib import Path

import pandas as pd
from gensim.models import Word2Vec


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT_DIR / "data/splits/train.csv"

OUTPUT_DIR = ROOT_DIR / "outputs/c2/word2vec"
MODEL_DIR = ROOT_DIR / "outputs/models/c2/word2vec"


# ============================================================
# 2. WORD2VEC CONFIGURATION
# ============================================================

SEED = 42
MIN_COUNT = 1
WORKERS = 1
EPOCHS = 30

VECTOR_SIZES = [100, 200]
WINDOW_SIZES = [5, 10]
SG_VALUES = [0, 1]


# ============================================================
# 3. LOAD TRAINING SENTENCES
# ============================================================

def load_training_sentences():

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    df = pd.read_csv(TRAIN_PATH)

    required_columns = [
        "candidate_id",
        "jd_id",
        "raw_text_processed",
        "jd_processed",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if "split" in df.columns:

        splits = set(
            df["split"].dropna().unique()
        )

        if splits != {"train"}:
            raise ValueError(
                f"Expected only training data, found: {splits}"
            )

    sentences = []

    # Unique candidate resumes
    unique_cvs = (
        df[
            ["candidate_id", "raw_text_processed"]
        ]
        .dropna(subset=["raw_text_processed"])
        .drop_duplicates(subset=["candidate_id"])
    )

    for text in unique_cvs["raw_text_processed"]:

        tokens = str(text).split()

        if tokens:
            sentences.append(tokens)

    # Unique training job descriptions
    unique_jds = (
        df[
            ["jd_id", "jd_processed"]
        ]
        .dropna(subset=["jd_processed"])
        .drop_duplicates(subset=["jd_id"])
    )

    for text in unique_jds["jd_processed"]:

        tokens = str(text).split()

        if tokens:
            sentences.append(tokens)

    if not sentences:
        raise ValueError(
            "No valid training sentences found."
        )

    vocabulary = {
        token
        for sentence in sentences
        for token in sentence
    }

    total_tokens = sum(
        len(sentence)
        for sentence in sentences
    )

    print("\n" + "=" * 60)
    print("WORD2VEC TRAINING CORPUS")
    print("=" * 60)

    print("Unique CV documents:", len(unique_cvs))
    print("Unique JD documents:", len(unique_jds))
    print("Total training documents:", len(sentences))
    print("Total tokens:", total_tokens)
    print("Unique vocabulary:", len(vocabulary))

    print("=" * 60)

    return sentences


# ============================================================
# 4. TRAIN WORD2VEC EXPERIMENTS
# ============================================================

def train_experiments(sentences):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    total_experiments = (
        len(VECTOR_SIZES)
        * len(WINDOW_SIZES)
        * len(SG_VALUES)
    )

    experiment_number = 0

    for vector_size in VECTOR_SIZES:

        for window_size in WINDOW_SIZES:

            for sg in SG_VALUES:

                experiment_number += 1

                model_type = (
                    "Skip-gram" if sg == 1 else "CBOW"
                )

                model_name = (
                    f"{'skipgram' if sg == 1 else 'cbow'}"
                    f"_dim{vector_size}"
                    f"_window{window_size}"
                )

                print("\n" + "-" * 60)

                print(
                    f"Experiment {experiment_number}"
                    f"/{total_experiments}"
                )

                print("Model:", model_type)
                print("Vector size:", vector_size)
                print("Window size:", window_size)
                print("Epochs:", EPOCHS)

                model = Word2Vec(
                    vector_size=vector_size,
                    window=window_size,
                    min_count=MIN_COUNT,
                    workers=WORKERS,
                    sg=sg,
                    seed=SEED,
                    negative=5,
                    sample=0.001,
                )

                model.build_vocab(sentences)

                model.train(
                    sentences,
                    total_examples=model.corpus_count,
                    epochs=EPOCHS,
                )

                model_path = (
                    MODEL_DIR / f"{model_name}.model"
                )

                model.save(str(model_path))

                result = {
                    "model": model_name,
                    "model_type": model_type,
                    "vector_size": vector_size,
                    "window_size": window_size,
                    "epochs": EPOCHS,
                    "vocabulary_size": len(model.wv),
                    "training_documents": model.corpus_count,
                    "total_words": model.corpus_total_words,
                    "model_path": str(model_path),
                }

                results.append(result)

                print(
                    "Vocabulary size:",
                    len(model.wv)
                )

                print(
                    "Model saved:",
                    model_path
                )

    results_df = pd.DataFrame(results)

    results_path = (
        OUTPUT_DIR / "word2vec_experiment_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("WORD2VEC TRAINING COMPLETED")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nResults saved to:")
    print(results_path)


# ============================================================
# 5. MAIN
# ============================================================

def main():

    print("\nStarting Word2Vec training...")

    sentences = load_training_sentences()

    train_experiments(sentences)


if __name__ == "__main__":
    main()