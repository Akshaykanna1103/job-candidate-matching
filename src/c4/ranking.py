
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..c3.skill_matching import match_skill_texts


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
SPLIT_DIR = DATA_DIR / "splits"

TFIDF_DIR = ROOT_DIR / "outputs/c2/tfidf"

WORD2VEC_DIR = ROOT_DIR / "outputs/c2/word2vec_pooling"

OUTPUT_DIR = ROOT_DIR / "outputs/c4"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

TOP_K = 5
NDCG_K = 10

# Candidate semantic weights.
# Skill weight = 1 - semantic weight.
FUSION_WEIGHTS = [
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
]

# Validation tie-breaking order:
# NDCG@10 first, then MAP, then Recall@5.
WORD2VEC_TIE_BREAKERS = [
    "ndcg_at_10",
    "map",
    "recall_at_5",
]


# ============================================================
# 2. DATA LOADING
# ============================================================

def load_split_data(split):

    path = SPLIT_DIR / f"{split}.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing split file: {path}"
        )

    df = pd.read_csv(path)

    required_columns = [
        "candidate_id",
        "jd_id",
        "candidate_family",
        "jd_family",
        "label",
        "skills_processed",
        "jd_processed",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {path}: {missing}"
        )

    if df.duplicated(
        subset=["candidate_id", "jd_id"]
    ).any():
        raise ValueError(
            f"Duplicate candidate-JD pairs in {path}"
        )

    return df


# ============================================================
# 3. LOAD SIMILARITY FILES
# ============================================================

def get_score_column(df):

    possible_columns = [
        "tfidf_cosine_similarity",
        "similarity",
        "cosine_similarity",
    ]

    for column in possible_columns:

        if column in df.columns:
            return column

    raise ValueError(
        "No recognized similarity column found. "
        f"Available columns: {df.columns.tolist()}"
    )


def load_similarity_file(path, score_name):

    if not path.exists():
        raise FileNotFoundError(
            f"Similarity file not found: {path}"
        )

    df = pd.read_csv(path)

    required = [
        "candidate_id",
        "jd_id",
        "label",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {path}: {missing}"
        )

    source_column = get_score_column(df)

    result = df[
        ["candidate_id", "jd_id", "label", source_column]
    ].copy()

    result = result.rename(
        columns={source_column: score_name}
    )

    if result.duplicated(
        subset=["candidate_id", "jd_id"]
    ).any():
        raise ValueError(
            f"Duplicate pairs in similarity file: {path}"
        )

    if result[score_name].isna().any():
        raise ValueError(
            f"Missing similarity values in {path}"
        )

    return result


def load_tfidf_similarity(split):

    path = (
        TFIDF_DIR /
        f"{split}_similarities.csv"
    )

    return load_similarity_file(
        path,
        "tfidf_similarity",
    )


# ============================================================
# 4. DISCOVER WORD2VEC CONFIGURATIONS
# ============================================================

def discover_word2vec_files(split):

    files = sorted(
        WORD2VEC_DIR.glob(
            f"*/*_{split}_similarities.csv"
        )
    )

    if not files:
        raise FileNotFoundError(
            f"No Word2Vec files found for split: {split}"
        )

    configurations = {}

    for path in files:

        filename = path.name

        if filename.startswith("mean_"):
            pooling = "mean"

        elif filename.startswith("tfidf_weighted_"):
            pooling = "tfidf_weighted"

        else:
            continue

        experiment = path.parent.name

        config_name = f"{experiment}_{pooling}"

        configurations[config_name] = path

    return configurations


def load_word2vec_similarity(path):

    return load_similarity_file(
        path,
        "word2vec_similarity",
    )


# ============================================================
# 5. VALIDATE AND MERGE SCORES
# ============================================================

def merge_scores(base_df, score_df, score_column):

    merged = base_df.merge(
        score_df[
            [
                "candidate_id",
                "jd_id",
                "label",
                score_column,
            ]
        ],
        on=["candidate_id", "jd_id"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_source"),
    )

    if len(merged) != len(base_df):
        raise ValueError(
            "Pair count changed during similarity merge."
        )

    if merged[score_column].isna().any():
        missing = merged[
            merged[score_column].isna()
        ][["candidate_id", "jd_id"]]

        raise ValueError(
            f"Missing similarity scores:\n{missing.head()}"
        )

    if not (
        merged["label"] == merged["label_source"]
    ).all():
        raise ValueError(
            "Labels do not match between source datasets."
        )

    merged = merged.drop(
        columns=["label_source"]
    )

    return merged


# ============================================================
# 6. C3 SKILL MATCHING
# ============================================================

def calculate_skill_scores(df):

    results = []

    for row in df.itertuples(index=False):

        result = match_skill_texts(
            row.jd_processed,
            row.skills_processed,
        )

        results.append({
            "candidate_id": row.candidate_id,
            "jd_id": row.jd_id,
            "skill_jaccard": result["jaccard_score"],
            "skill_fuzzy": result["fuzzy_score"],
            "skill_match_score": result["combined_score"],
            "matched_skills": json.dumps(
                result["matches"]
            ),
            "unmatched_jd_skills": json.dumps(
                result["unmatched_jd_skills"]
            ),
        })

    skill_df = pd.DataFrame(results)

    if skill_df["skill_match_score"].isna().any():
        raise ValueError(
            "Skill matching produced missing scores."
        )

    return skill_df


# ============================================================
# 7. NORMALIZE SEMANTIC SCORES FOR FUSION
# ============================================================

def minmax_normalize_by_jd(
    df,
    score_column,
    normalized_column,
):

    result = df.copy()

    def normalize_group(series):

        minimum = series.min()
        maximum = series.max()

        if np.isclose(maximum, minimum):
            return pd.Series(
                np.zeros(len(series)),
                index=series.index,
            )

        return (
            (series - minimum) /
            (maximum - minimum)
        )

    result[normalized_column] = (
        result.groupby("jd_id")[score_column]
        .transform(normalize_group)
    )

    return result


# ============================================================
# 8. RANKING METRICS
# ============================================================

def precision_at_k(relevance, k=5):

    relevance = np.asarray(relevance)[:k]

    if len(relevance) == 0:
        return 0.0

    return float(
        np.sum(relevance) / k
    )


def recall_at_k(relevance, total_relevant, k=5):

    relevance = np.asarray(relevance)[:k]

    if total_relevant == 0:
        return 0.0

    return float(
        np.sum(relevance) / total_relevant
    )


def average_precision(relevance):

    relevance = np.asarray(relevance)

    total_relevant = np.sum(relevance)

    if total_relevant == 0:
        return 0.0

    cumulative_relevant = np.cumsum(relevance)

    positions = np.arange(
        1,
        len(relevance) + 1,
    )

    precision_values = (
        cumulative_relevant / positions
    )

    relevant_positions = np.where(
        relevance == 1
    )[0]

    return float(
        np.sum(
            precision_values[relevant_positions]
        ) / total_relevant
    )


def ndcg_at_k(relevance, k=10):

    relevance = np.asarray(relevance)[:k]

    if len(relevance) == 0:
        return 0.0

    discounts = np.log2(
        np.arange(2, len(relevance) + 2)
    )

    gains = (
        (2 ** relevance - 1) / discounts
    )

    dcg = np.sum(gains)

    ideal_relevance = np.sort(
        relevance
    )[::-1]

    ideal_gains = (
        (2 ** ideal_relevance - 1) /
        discounts
    )

    idcg = np.sum(ideal_gains)

    if idcg == 0:
        return 0.0

    return float(dcg / idcg)


def mean_reciprocal_rank(relevance):

    relevant_positions = np.where(
        np.asarray(relevance) == 1
    )[0]

    if len(relevant_positions) == 0:
        return 0.0

    first_position = relevant_positions[0] + 1

    return float(1.0 / first_position)


# ============================================================
# 9. EVALUATE RANKING PER JOB DESCRIPTION
# ============================================================

def evaluate_ranking(
    df,
    score_column,
    configuration_name,
):

    results = []

    for jd_id, group in df.groupby("jd_id"):

        ranked = group.sort_values(
            score_column,
            ascending=False,
            kind="mergesort",
        )

        relevance = ranked["label"].to_numpy()

        total_relevant = int(
            np.sum(relevance)
        )

        results.append({

            "configuration": configuration_name,

            "jd_id": jd_id,

            "candidate_count": len(ranked),

            "relevant_count": total_relevant,

            "precision_at_5": precision_at_k(
                relevance,
                TOP_K,
            ),

            "recall_at_5": recall_at_k(
                relevance,
                total_relevant,
                TOP_K,
            ),

            "map": average_precision(
                relevance
            ),

            "ndcg_at_10": ndcg_at_k(
                relevance,
                NDCG_K,
            ),

            "mrr": mean_reciprocal_rank(
                relevance
            ),
        })

    return pd.DataFrame(results)


def aggregate_metrics(per_jd_metrics):

    metric_columns = [
        "precision_at_5",
        "recall_at_5",
        "map",
        "ndcg_at_10",
        "mrr",
    ]

    summary = (
        per_jd_metrics
        .groupby("configuration")[metric_columns]
        .mean()
        .reset_index()
    )

    return summary


# ============================================================
# 10. BUILD RANKED CANDIDATE OUTPUT
# ============================================================

def build_ranked_candidates(
    df,
    score_column,
    configuration_name,
):

    ranked = df.copy()

    ranked = ranked.sort_values(
        ["jd_id", score_column],
        ascending=[True, False],
        kind="mergesort",
    )

    ranked["rank"] = (
        ranked.groupby("jd_id")
        .cumcount() + 1
    )

    ranked["configuration"] = (
        configuration_name
    )

    return ranked


# ============================================================
# 11. SELECT BEST WORD2VEC USING VALIDATION
# ============================================================

def select_best_word2vec(validation_df):

    configurations = discover_word2vec_files(
        "validation"
    )

    evaluation_records = []

    for config_name, path in configurations.items():

        similarity_df = load_word2vec_similarity(
            path
        )

        merged = merge_scores(
            validation_df,
            similarity_df,
            "word2vec_similarity",
        )

        metrics = evaluate_ranking(
            merged,
            "word2vec_similarity",
            config_name,
        )

        summary = aggregate_metrics(metrics)

        record = summary.iloc[0].to_dict()

        evaluation_records.append(record)

    comparison = pd.DataFrame(
        evaluation_records
    )

    comparison = comparison.sort_values(
        WORD2VEC_TIE_BREAKERS,
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)

    comparison.to_csv(
        OUTPUT_DIR /
        "word2vec_validation_model_selection.csv",
        index=False,
    )

    selected = comparison.iloc[0]["configuration"]

    print("\nWORD2VEC VALIDATION MODEL SELECTION")

    print(
        comparison.head(10).to_string(index=False)
    )

    print(
        f"\nSelected Word2Vec model: {selected}"
    )

    with open(
        OUTPUT_DIR /
        "selected_word2vec_model.json",
        "w",
    ) as file:

        json.dump({
            "selected_configuration": selected,
            "selection_split": "validation",
            "selection_criteria": WORD2VEC_TIE_BREAKERS,
        }, file, indent=4)

    return selected


# ============================================================
# 12. TUNE FUSION WEIGHT ON VALIDATION
# ============================================================

def tune_fusion_weight(validation_df):

    records = []

    for semantic_weight in FUSION_WEIGHTS:

        skill_weight = 1.0 - semantic_weight

        temp = validation_df.copy()

        temp["fused_score"] = (
            semantic_weight *
            temp["semantic_normalized"]
            +
            skill_weight *
            temp["skill_match_score"]
        )

        metrics = evaluate_ranking(
            temp,
            "fused_score",
            f"fused_{semantic_weight:.2f}",
        )

        summary = aggregate_metrics(metrics)

        row = summary.iloc[0].to_dict()

        row["semantic_weight"] = semantic_weight
        row["skill_weight"] = skill_weight

        records.append(row)

    comparison = pd.DataFrame(records)

    comparison = comparison.sort_values(
        [
            "ndcg_at_10",
            "map",
            "recall_at_5",
        ],
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)

    comparison.to_csv(
        OUTPUT_DIR /
        "fusion_weight_validation.csv",
        index=False,
    )

    best = comparison.iloc[0]

    selected_weight = float(
        best["semantic_weight"]
    )

    print("\nFUSION WEIGHT VALIDATION")

    print(
        comparison.to_string(index=False)
    )

    print(
        f"\nSelected semantic weight: {selected_weight}"
    )

    print(
        f"Selected skill weight: {1.0 - selected_weight}"
    )

    return selected_weight


# ============================================================
# 13. RUN CONFIGURATIONS FOR A SPLIT
# ============================================================

def run_split(
    split,
    selected_word2vec,
    semantic_weight,
    save_rankings=True,
):

    print("\n" + "=" * 70)
    print(f"RUNNING C4 RANKING: {split.upper()}")
    print("=" * 70)

    base = load_split_data(split)

    # TF-IDF similarity
    tfidf = load_tfidf_similarity(split)

    data = merge_scores(
        base,
        tfidf,
        "tfidf_similarity",
    )

    # Selected Word2Vec similarity
    word2vec_files = discover_word2vec_files(
        split
    )

    if selected_word2vec not in word2vec_files:
        raise FileNotFoundError(
            f"Selected Word2Vec configuration "
            f"{selected_word2vec} not found for {split}"
        )

    word2vec = load_word2vec_similarity(
        word2vec_files[selected_word2vec]
    )

    data = merge_scores(
        data,
        word2vec,
        "word2vec_similarity",
    )

    # C3 skill scores
    skill_scores = calculate_skill_scores(data)

    data = data.merge(
        skill_scores,
        on=["candidate_id", "jd_id"],
        how="left",
        validate="one_to_one",
    )

    if data["skill_match_score"].isna().any():
        raise ValueError(
            "Some candidates have missing skill scores."
        )

    # Normalize semantic scores per JD
    data = minmax_normalize_by_jd(
        data,
        "tfidf_similarity",
        "tfidf_normalized",
    )

    data = minmax_normalize_by_jd(
        data,
        "word2vec_similarity",
        "word2vec_normalized",
    )

    # Fusion configurations
    skill_weight = 1.0 - semantic_weight

    data["tfidf_fused_score"] = (
        semantic_weight * data["tfidf_normalized"]
        +
        skill_weight * data["skill_match_score"]
    )

    data["word2vec_fused_score"] = (
        semantic_weight * data["word2vec_normalized"]
        +
        skill_weight * data["skill_match_score"]
    )

    configurations = {
        "tfidf_only": "tfidf_similarity",
        "word2vec_only": "word2vec_similarity",
        "tfidf_plus_skill": "tfidf_fused_score",
        "word2vec_plus_skill": "word2vec_fused_score",
    }

    all_metrics = []
    all_rankings = []

    for config_name, score_column in configurations.items():

        metrics = evaluate_ranking(
            data,
            score_column,
            config_name,
        )

        all_metrics.append(metrics)

        if save_rankings:

            ranked = build_ranked_candidates(
                data,
                score_column,
                config_name,
            )

            all_rankings.append(ranked)

    per_jd = pd.concat(
        all_metrics,
        ignore_index=True,
    )

    summary = aggregate_metrics(per_jd)

    per_jd.to_csv(
        OUTPUT_DIR /
        f"ranking_metrics_{split}_per_jd.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR /
        f"ranking_metrics_{split}_summary.csv",
        index=False,
    )

    if save_rankings:

        rankings = pd.concat(
            all_rankings,
            ignore_index=True,
        )

        rankings.to_csv(
            OUTPUT_DIR /
            f"ranked_candidates_{split}.csv",
            index=False,
        )

    print("\nRANKING METRICS")

    print(
        summary.to_string(index=False)
    )

    return data, per_jd, summary


# ============================================================
# 14. TOP-10 ERROR ANALYSIS FOR TWO JOB DESCRIPTIONS
# ============================================================

def generate_top10_error_analysis(data):

    selected_jds = [
        "JD_001",
        "JD_003",
    ]

    configurations = {
        "tfidf_only": "tfidf_similarity",
        "word2vec_only": "word2vec_similarity",
        "tfidf_plus_skill": "tfidf_fused_score",
        "word2vec_plus_skill": "word2vec_fused_score",
    }

    records = []

    for jd_id in selected_jds:

        jd_data = data[
            data["jd_id"] == jd_id
        ]

        if jd_data.empty:
            continue

        for config_name, score_column in configurations.items():

            ranked = jd_data.sort_values(
                score_column,
                ascending=False,
                kind="mergesort",
            ).head(10)

            for position, row in enumerate(
                ranked.itertuples(index=False),
                start=1,
            ):

                records.append({

                    "jd_id": jd_id,

                    "configuration": config_name,

                    "rank": position,

                    "candidate_id": row.candidate_id,

                    "candidate_family": row.candidate_family,

                    "jd_family": row.jd_family,

                    "relevant": row.label,

                    "ranking_score": getattr(
                        row,
                        score_column,
                    ),

                    "tfidf_similarity": row.tfidf_similarity,

                    "word2vec_similarity": row.word2vec_similarity,

                    "skill_match_score": row.skill_match_score,

                    "matched_skills": row.matched_skills,

                    "unmatched_jd_skills": row.unmatched_jd_skills,
                })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_DIR /
        "top10_error_analysis.csv",
        index=False,
    )

    print(
        "\nTop-10 error analysis saved."
    )

    return result


# ============================================================
# 15. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("C4 DOCUMENT RANKING AND SCORE FUSION")
    print("=" * 70)

    # Load validation data
    validation_base = load_split_data(
        "validation"
    )

    validation_tfidf = load_tfidf_similarity(
        "validation"
    )

    validation_data = merge_scores(
        validation_base,
        validation_tfidf,
        "tfidf_similarity",
    )

    # Select best Word2Vec configuration using validation
    selected_word2vec = select_best_word2vec(
        validation_base
    )

    # Load selected Word2Vec validation scores
    validation_word2vec_files = (
        discover_word2vec_files("validation")
    )

    validation_word2vec = load_word2vec_similarity(
        validation_word2vec_files[selected_word2vec]
    )

    validation_data = merge_scores(
        validation_data,
        validation_word2vec,
        "word2vec_similarity",
    )

    # Calculate C3 skill scores on validation
    validation_skills = calculate_skill_scores(
        validation_data
    )

    validation_data = validation_data.merge(
        validation_skills,
        on=["candidate_id", "jd_id"],
        how="left",
        validate="one_to_one",
    )

    validation_data = minmax_normalize_by_jd(
        validation_data,
        "word2vec_similarity",
        "semantic_normalized",
    )

    # Tune fusion weight on validation only
    selected_weight = tune_fusion_weight(
        validation_data
    )

    # Run train, validation and test using the fixed
    # selected model and selected fusion weight.
    split_results = {}

    for split in SPLITS:

        data, metrics, summary = run_split(
            split,
            selected_word2vec,
            selected_weight,
        )

        split_results[split] = {
            "data": data,
            "metrics": metrics,
            "summary": summary,
        }

    # Test-set top-10 error analysis
    test_data = split_results["test"]["data"]

    generate_top10_error_analysis(
        test_data
    )

    # Save experiment metadata
    metadata = {

        "selected_word2vec": selected_word2vec,

        "selected_semantic_weight": selected_weight,

        "selected_skill_weight": (
            1.0 - selected_weight
        ),

        "fusion_formula": (
            "semantic_weight * normalized_semantic_score "
            "+ skill_weight * skill_match_score"
        ),

        "semantic_normalization": (
            "Per-JD min-max normalization"
        ),

        "word2vec_selection_split": "validation",

        "fusion_tuning_split": "validation",

        "final_evaluation_split": "test",

        "ranking_metrics": [
            "Precision@5",
            "Recall@5",
            "MAP",
            "NDCG@10",
            "MRR",
        ],
    }

    with open(
        OUTPUT_DIR / "c4_experiment_metadata.json",
        "w",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("C4 RANKING PIPELINE COMPLETED")
    print("=" * 70)

    print("\nSelected Word2Vec:")
    print(selected_word2vec)

    print("\nSelected fusion weights:")
    print(
        f"Semantic: {selected_weight:.2f}"
    )
    print(
        f"Skill: {1.0 - selected_weight:.2f}"
    )


if __name__ == "__main__":
    main()
