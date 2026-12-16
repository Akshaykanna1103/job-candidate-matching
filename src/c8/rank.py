
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity

from src.c1.preprocessing import preprocess_text
from src.c3.skill_matching import match_skill_sections


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

CANDIDATE_PATH = ROOT_DIR / "data/processed/cleaned_resumes.csv"
JD_PATH = ROOT_DIR / "data/processed/cleaned_job_descriptions.csv"

TFIDF_PATH = ROOT_DIR / "outputs/models/c2/tfidf_vectorizer.joblib"

WORD2VEC_PATH = (
    ROOT_DIR
    / "outputs/models/c2/word2vec/cbow_dim100_window10.model"
)

NN_MODEL_PATH = ROOT_DIR / "outputs/models/c6/best_nn_model.joblib"
NN_SCALER_PATH = ROOT_DIR / "outputs/models/c6/nn_scaler.joblib"

C4_CONFIG_PATH = ROOT_DIR / "outputs/c4/selected_word2vec_model.json"
NN_CONFIG_PATH = ROOT_DIR / "outputs/c6/best_nn_config.json"

OUTPUT_DIR = ROOT_DIR / "outputs/c8"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEMANTIC_WEIGHT = 0.70
SKILL_WEIGHT = 0.30

FEATURE_COLUMNS = [
    "tfidf_similarity",
    "word2vec_similarity",
    "skill_jaccard",
    "skill_fuzzy",
]


# ============================================================
# 2. LOAD TRAINED MODELS
# ============================================================

def load_models():

    required_files = [
        CANDIDATE_PATH,
        TFIDF_PATH,
        WORD2VEC_PATH,
        NN_MODEL_PATH,
        NN_SCALER_PATH,
        C4_CONFIG_PATH,
        NN_CONFIG_PATH,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    print("\nLOADING TRAINED MODELS")

    tfidf_vectorizer = joblib.load(TFIDF_PATH)

    word2vec_model = Word2Vec.load(
        str(WORD2VEC_PATH)
    )

    nn_model = joblib.load(NN_MODEL_PATH)
    nn_scaler = joblib.load(NN_SCALER_PATH)

    with open(C4_CONFIG_PATH, "r") as file:
        c4_config = json.load(file)

    with open(NN_CONFIG_PATH, "r") as file:
        nn_config = json.load(file)

    if (
        c4_config["selected_configuration"]
        != "cbow_dim100_window10_mean"
    ):
        raise ValueError(
            "Unexpected selected Word2Vec configuration."
        )

    if nn_scaler.n_features_in_ != len(FEATURE_COLUMNS):
        raise ValueError(
            "Neural-network scaler feature count mismatch."
        )

    print("TF-IDF vectorizer loaded.")
    print("Word2Vec model loaded.")
    print("Neural-network model loaded.")
    print("Neural-network scaler loaded.")

    print(
        "Word2Vec vocabulary size:",
        len(word2vec_model.wv)
    )

    return (
        tfidf_vectorizer,
        word2vec_model,
        nn_model,
        nn_scaler,
    )


# ============================================================
# 3. LOAD CANDIDATE DATA
# ============================================================

def load_candidates():

    candidates = pd.read_csv(CANDIDATE_PATH)

    required_columns = [
        "candidate_id",
        "raw_text_processed",
        "skills_processed",
    ]

    missing = [
        column
        for column in required_columns
        if column not in candidates.columns
    ]

    if missing:
        raise ValueError(
            f"Missing candidate columns: {missing}"
        )

    candidates = candidates.drop_duplicates(
        subset=["candidate_id"]
    ).copy()

    candidates["raw_text_processed"] = (
        candidates["raw_text_processed"].fillna("")
    )

    candidates["skills_processed"] = (
        candidates["skills_processed"].fillna("")
    )

    if candidates.empty:
        raise ValueError(
            "Candidate dataset is empty."
        )

    print(
        f"\nCandidates loaded: {len(candidates)}"
    )

    return candidates


# ============================================================
# 4. GET JOB DESCRIPTION
# ============================================================

def get_job_description(args):

    if args.jd_id:

        jd_df = pd.read_csv(JD_PATH)

        matching_jd = jd_df[
            jd_df["jd_id"].astype(str) == str(args.jd_id)
        ]

        if matching_jd.empty:
            raise ValueError(
                f"JD ID not found: {args.jd_id}"
            )

        jd_processed = str(
            matching_jd.iloc[0]["jd_processed"]
        )

        jd_id = str(args.jd_id)

    else:

        if args.jd_text:
            raw_jd = args.jd_text

        else:
            jd_file = Path(args.jd_file)

            if not jd_file.exists():
                raise FileNotFoundError(jd_file)

            raw_jd = jd_file.read_text(
                encoding="utf-8"
            )

        if not raw_jd.strip():
            raise ValueError(
                "Job description cannot be empty."
            )

        processed = preprocess_text(raw_jd)

        jd_processed = processed["processed_text"]
        jd_id = "CUSTOM_JD"

    if not jd_processed.strip():
        raise ValueError(
            "Job description produced no usable tokens."
        )

    print(f"\nJob Description: {jd_id}")

    print(
        "Processed JD token count:",
        len(jd_processed.split())
    )

    return jd_id, jd_processed


# ============================================================
# 5. WORD2VEC MEAN POOLING WITH OOV ANALYSIS
# ============================================================

def mean_pooling(tokens, model):
    """
    Generate a document vector using mean pooling.

    Returns:
        document_vector:
            Mean of available Word2Vec token vectors.

        oov_count:
            Number of tokens absent from Word2Vec vocabulary.

        coverage:
            Percentage of token occurrences represented
            in the Word2Vec vocabulary.

        total_tokens:
            Total number of tokens in the document.
    """

    vectors = []

    oov_count = 0
    total_tokens = len(tokens)

    if total_tokens == 0:

        return (
            np.zeros(model.vector_size),
            0,
            0.0,
            0,
        )

    for token in tokens:

        if token in model.wv:

            vectors.append(
                model.wv[token]
            )

        else:

            oov_count += 1

    known_count = len(vectors)

    coverage = known_count / total_tokens

    if not vectors:

        return (
            np.zeros(model.vector_size),
            oov_count,
            coverage,
            total_tokens,
        )

    document_vector = np.mean(
        vectors,
        axis=0
    )

    return (
        document_vector,
        oov_count,
        coverage,
        total_tokens,
    )


# ============================================================
# 6. MIN-MAX NORMALISATION
# ============================================================

def minmax_normalize(scores):

    scores = np.asarray(
        scores,
        dtype=float
    )

    minimum = np.min(scores)
    maximum = np.max(scores)

    if np.isclose(maximum, minimum):
        return np.zeros(len(scores))

    return (
        (scores - minimum)
        / (maximum - minimum)
    )


# ============================================================
# 7. GENERATE SEMANTIC SIMILARITY SCORES
# ============================================================

def calculate_semantic_scores(
    candidates,
    jd_processed,
    tfidf_vectorizer,
    word2vec_model,
):

    print("\nCALCULATING SEMANTIC SIMILARITY")

    candidate_documents = (
        candidates["raw_text_processed"].tolist()
    )

    # --------------------------------------------------------
    # TF-IDF SIMILARITY
    # --------------------------------------------------------

    cv_tfidf = tfidf_vectorizer.transform(
        candidate_documents
    )

    jd_tfidf = tfidf_vectorizer.transform(
        [jd_processed]
    )

    tfidf_scores = cosine_similarity(
        jd_tfidf,
        cv_tfidf,
    ).ravel()

    # --------------------------------------------------------
    # WORD2VEC JD VECTOR
    # --------------------------------------------------------

    jd_tokens = jd_processed.split()

    (
        jd_vector,
        jd_oov,
        jd_coverage,
        jd_total_tokens,
    ) = mean_pooling(
        jd_tokens,
        word2vec_model
    )

    # --------------------------------------------------------
    # WORD2VEC CANDIDATE VECTORS
    # --------------------------------------------------------

    cv_vectors = []

    cv_oov_counts = []
    cv_coverages = []
    cv_total_tokens = []

    for document in candidate_documents:

        tokens = document.split()

        (
            vector,
            oov_count,
            coverage,
            total_tokens,
        ) = mean_pooling(
            tokens,
            word2vec_model
        )

        cv_vectors.append(vector)

        cv_oov_counts.append(oov_count)
        cv_coverages.append(coverage)
        cv_total_tokens.append(total_tokens)

    cv_vectors = np.asarray(
        cv_vectors
    )

    # --------------------------------------------------------
    # WORD2VEC COSINE SIMILARITY
    # --------------------------------------------------------

    word2vec_scores = cosine_similarity(
        jd_vector.reshape(1, -1),
        cv_vectors,
    ).ravel()

    # --------------------------------------------------------
    # COVERAGE-AWARE DIAGNOSTICS
    # --------------------------------------------------------

    jd_coverage_array = np.full(
        len(candidates),
        jd_coverage,
        dtype=float
    )

    cv_coverage_array = np.asarray(
        cv_coverages,
        dtype=float
    )

    # Combined vocabulary coverage.
    #
    # This is a diagnostic reliability indicator.
    # It is NOT used in the final ranking score.

    combined_coverage = (
        jd_coverage_array * cv_coverage_array
    )

    coverage_adjusted_similarity = (
        word2vec_scores * combined_coverage
    )

    # --------------------------------------------------------
    # PRINT DIAGNOSTICS
    # --------------------------------------------------------

    print("\nWORD2VEC VOCABULARY COVERAGE")
    print("-" * 50)

    print(
        f"JD total tokens: {jd_total_tokens}"
    )

    print(
        f"JD OOV tokens: {jd_oov}"
    )

    print(
        f"JD vocabulary coverage: {jd_coverage:.2%}"
    )

    print(
        f"Total candidate OOV tokens: {sum(cv_oov_counts)}"
    )

    if cv_coverages:

        print(
            "Average candidate vocabulary coverage:",
            f"{np.mean(cv_coverage_array):.2%}"
        )

        print(
            "Minimum candidate vocabulary coverage:",
            f"{np.min(cv_coverage_array):.2%}"
        )

        print(
            "Maximum candidate vocabulary coverage:",
            f"{np.max(cv_coverage_array):.2%}"
        )

    print("-" * 50)

    print("TF-IDF similarities generated.")
    print("Word2Vec similarities generated.")

    return {
        "tfidf_scores": tfidf_scores,
        "word2vec_scores": word2vec_scores,
        "jd_oov_count": jd_oov,
        "jd_coverage": jd_coverage,
        "jd_total_tokens": jd_total_tokens,
        "candidate_oov_counts": cv_oov_counts,
        "candidate_coverages": cv_coverages,
        "candidate_total_tokens": cv_total_tokens,
        "combined_coverage": combined_coverage,
        "coverage_adjusted_similarity": (
            coverage_adjusted_similarity
        ),
    }


# ============================================================
# 8. GENERATE C3 SKILL MATCH SCORES
# ============================================================


def calculate_skill_scores(
    candidates,
    jd_processed,
):

    print("\nCALCULATING SECTION-AWARE SKILL MATCH SCORES")

    results = []

    section_columns = {
        "skills": "skills_processed",
        "experience": "experience_text_processed",
        "projects": "projects_processed",
        "education": "education_processed",
        "summary": "summary_processed",
    }

    for _, candidate in candidates.iterrows():

        cv_sections = {}

        for section_name, column_name in section_columns.items():

            if column_name in candidates.columns:

                value = candidate[column_name]

                cv_sections[section_name] = (
                    value if isinstance(value, str) else ""
                )

            else:
                cv_sections[section_name] = ""

        result = match_skill_sections(
            jd_processed,
            cv_sections,
        )

        results.append({

            "skill_jaccard": result["jaccard_score"],

            "skill_fuzzy": result["fuzzy_score"],

            "skill_match_score": result["combined_score"],

            "matched_skills": result["matches"],

            "unmatched_jd_skills": (
                result["unmatched_jd_skills"]
            ),

            "unmatched_cv_skills": (
                result["unmatched_cv_skills"]
            ),

            "skill_evidence": result["skill_evidence"],

            "section_skills": result["section_skills"],
        })

    skill_df = pd.DataFrame(results)

    return skill_df


# ============================================================
# 9. RANK CANDIDATES
# ============================================================

def rank_candidates(
    candidates,
    jd_processed,
    models,
):

    (
        tfidf_vectorizer,
        word2vec_model,
        nn_model,
        nn_scaler,
    ) = models

    candidates = (
        candidates.reset_index(drop=True).copy()
    )

    # --------------------------------------------------------
    # SEMANTIC SIMILARITY
    # --------------------------------------------------------

    semantic_results = calculate_semantic_scores(
        candidates,
        jd_processed,
        tfidf_vectorizer,
        word2vec_model,
    )

    candidates["tfidf_similarity"] = (
        semantic_results["tfidf_scores"]
    )

    candidates["word2vec_similarity"] = (
        semantic_results["word2vec_scores"]
    )

    # --------------------------------------------------------
    # WORD2VEC COVERAGE DIAGNOSTICS
    # --------------------------------------------------------

    candidates["jd_word2vec_coverage"] = (
        semantic_results["jd_coverage"]
    )

    candidates["jd_oov_count"] = (
        semantic_results["jd_oov_count"]
    )

    candidates["jd_total_tokens"] = (
        semantic_results["jd_total_tokens"]
    )

    candidates["candidate_word2vec_coverage"] = (
        semantic_results["candidate_coverages"]
    )

    candidates["candidate_oov_count"] = (
        semantic_results["candidate_oov_counts"]
    )

    candidates["candidate_total_tokens"] = (
        semantic_results["candidate_total_tokens"]
    )

    candidates["combined_word2vec_coverage"] = (
        semantic_results["combined_coverage"]
    )

    candidates["coverage_adjusted_similarity"] = (
        semantic_results["coverage_adjusted_similarity"]
    )

    # --------------------------------------------------------
    # C3 SKILL MATCHING
    # --------------------------------------------------------

    skill_df = calculate_skill_scores(
        candidates,
        jd_processed,
    )

    candidates = pd.concat(
        [
            candidates.reset_index(drop=True),
            skill_df.reset_index(drop=True),
        ],
        axis=1,
    )

    # --------------------------------------------------------
    # C4: MIN-MAX NORMALISATION
    # --------------------------------------------------------

    candidates["word2vec_normalized"] = (
        minmax_normalize(
            candidates["word2vec_similarity"]
        )
    )

    candidates["tfidf_normalized"] = (
        minmax_normalize(
            candidates["tfidf_similarity"]
        )
    )

    # --------------------------------------------------------
    # C4: SELECTED 70:30 FUSION
    # --------------------------------------------------------

    candidates["final_ranking_score"] = (
        SEMANTIC_WEIGHT
        * candidates["word2vec_normalized"]
        +
        SKILL_WEIGHT
        * candidates["skill_match_score"]
    )

    # --------------------------------------------------------
    # C6: NEURAL NETWORK CLASSIFICATION
    #
    # Keep exactly the same four input features and order
    # used during C6 training.
    # --------------------------------------------------------

    X = candidates[
        FEATURE_COLUMNS
    ].to_numpy(dtype=float)

    X_scaled = nn_scaler.transform(X)

    probabilities = nn_model.predict_proba(
        X_scaled
    ).ravel()

    candidates["classifier_probability"] = (
        probabilities
    )

    # --------------------------------------------------------
    # RANK BY EXISTING C4 FUSION SCORE
    # --------------------------------------------------------

    candidates = candidates.sort_values(
        by="final_ranking_score",
        ascending=False,
    ).reset_index(drop=True)

    candidates.insert(
        0,
        "rank",
        np.arange(
            1,
            len(candidates) + 1
        ),
    )

    return candidates


# ============================================================
# 10. DISPLAY AND SAVE RESULTS
# ============================================================

def display_results(
    ranked_candidates,
    top_k,
    jd_id,
):

    display_columns = [
        "rank",
        "candidate_id",
        "word2vec_similarity",
        "jd_word2vec_coverage",
        "candidate_word2vec_coverage",
        "combined_word2vec_coverage",
        "coverage_adjusted_similarity",
        "skill_match_score",
        "classifier_probability",
        "final_ranking_score",
    ]

    print("\n" + "=" * 120)

    print(
        f"TOP {top_k} CANDIDATES FOR {jd_id}"
    )

    print("=" * 120)

    print(
        ranked_candidates[display_columns]
        .head(top_k)
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # TOP CANDIDATE SKILL BREAKDOWN
    # --------------------------------------------------------

    print("\nTOP CANDIDATE SKILL BREAKDOWN")

    for _, row in ranked_candidates.head(top_k).iterrows():

        print(
            f"\nRank {row['rank']}: "
            f"{row['candidate_id']}"
        )

        print(
            "Matched skills:",
            row["matched_skills"]
        )

        print(
            "Unmatched JD skills:",
            row["unmatched_jd_skills"]
        )

        print(
            "JD vocabulary coverage:",
            f"{row['jd_word2vec_coverage']:.2%}"
        )

        print(
            "Candidate vocabulary coverage:",
            f"{row['candidate_word2vec_coverage']:.2%}"
        )

        print(
            "Combined vocabulary coverage:",
            f"{row['combined_word2vec_coverage']:.2%}"
        )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR / "ranking_results.csv"
    )

    ranked_candidates.to_csv(
        output_path,
        index=False,
    )

    print("\nComplete ranking saved to:")
    print(output_path)


# ============================================================
# 11. COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Job-Candidate Matching Engine"
    )

    jd_group = parser.add_mutually_exclusive_group(
        required=True
    )

    jd_group.add_argument(
        "--jd-id",
        type=str,
        help="Use an existing JD ID, e.g. JD_001",
    )

    jd_group.add_argument(
        "--jd-text",
        type=str,
        help="Provide job description text directly",
    )

    jd_group.add_argument(
        "--jd-file",
        type=str,
        help="Provide a text file containing the job description",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of candidates to display",
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error(
            "--top-k must be at least 1"
        )

    print("\nJOB-CANDIDATE MATCHING ENGINE")
    print("=" * 50)

    models = load_models()

    candidates = load_candidates()

    jd_id, jd_processed = get_job_description(
        args
    )

    ranked_candidates = rank_candidates(
        candidates,
        jd_processed,
        models,
    )

    display_results(
        ranked_candidates,
        args.top_k,
        jd_id,
    )


if __name__ == "__main__":
    main()