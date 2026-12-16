
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "data/splits"
RESULT_DIR = ROOT / "outputs/c2/retrieval_evaluation"

print("\n========== DATASET LABEL DISTRIBUTION ==========")

for split in ["train", "validation", "test"]:

    df = pd.read_csv(SPLIT_DIR / f"{split}.csv")

    print(f"\n{split.upper()}")

    print(
        df.groupby("jd_id")["label"]
        .agg(["count", "sum", "mean"])
        .to_string()
    )


print("\n========== RETRIEVAL METRIC INSPECTION ==========")

results = pd.read_csv(
    RESULT_DIR / "per_job_description_metrics.csv"
)

for split in ["validation", "test"]:

    print(f"\n{split.upper()}")

    subset = results[
        (results["split"] == split)
        & (results["method"] == "TF-IDF baseline")
    ]

    print(
        subset[
            [
                "jd_id",
                "candidate_count",
                "relevant_candidates",
                "precision_at_5",
                "recall_at_5",
                "average_precision",
                "ndcg_at_10",
                "mrr",
            ]
        ].to_string(index=False)
    )


print("\n========== ANALYSIS COMPLETED ==========")
