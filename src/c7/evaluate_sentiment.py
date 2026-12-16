
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = ROOT_DIR / "outputs/c7/features"
MODEL_DIR = ROOT_DIR / "outputs/c7/models"
OUTPUT_DIR = ROOT_DIR / "outputs/c7/evaluation"

TEST_DATA_FILE = (
    ROOT_DIR / "data/processed/c7/feedback_test.csv"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPRESENTATIONS = [
    "tfidf",
    "word2vec_mean",
    "word2vec_tfidf_weighted"
]

ALGORITHMS = [
    "svm",
    "neural_network"
]

CLASS_NAMES = ["Negative", "Positive"]


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

    if not TEST_DATA_FILE.exists():
        raise FileNotFoundError(TEST_DATA_FILE)

    df = pd.read_csv(TEST_DATA_FILE)

    X_test_data = {}

    for representation in REPRESENTATIONS:

        feature_dir = FEATURE_DIR / representation

        X = np.load(
            feature_dir / "X_test.npy"
        )

        y = np.load(
            feature_dir / "y_test.npy"
        )

        if len(X) != len(df) or len(y) != len(df):
            raise ValueError(
                f"Test feature count mismatch: {representation}"
            )

        if not np.array_equal(
            y,
            df["label"].to_numpy()
        ):
            raise ValueError(
                f"Test label mismatch: {representation}"
            )

        X_test_data[representation] = (X, y)

    print("Test records:", len(df))
    print("Positive:", int((df["label"] == 1).sum()))
    print("Negative:", int((df["label"] == 0).sum()))

    return df, X_test_data


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(y_true, predictions):

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "macro_precision": float(
            precision_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0
            )
        )
    }


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    y_true,
    predictions,
    representation,
    algorithm
):

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        f"{algorithm.upper()} - {representation}"
    )

    plt.tight_layout()

    output_file = (
        OUTPUT_DIR
        / "confusion_matrices"
        / f"{representation}_{algorithm}_confusion_matrix.png"
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return matrix.tolist()


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_one_model(
    df,
    representation,
    algorithm,
    X_test,
    y_test
):

    print(
        f"\n========== {algorithm.upper()} | "
        f"{representation} =========="
    )

    model_dir = (
        MODEL_DIR / representation / algorithm
    )

    model_file = model_dir / "best_model.joblib"
    scaler_file = model_dir / "scaler.joblib"

    if not model_file.exists():
        raise FileNotFoundError(model_file)

    if not scaler_file.exists():
        raise FileNotFoundError(scaler_file)

    model = joblib.load(model_file)
    scaler = joblib.load(scaler_file)

    # Apply training-fitted scaler.
    X_test_scaled = scaler.transform(X_test)

    start_time = time.perf_counter()

    predictions = model.predict(X_test_scaled)

    inference_time = (
        time.perf_counter() - start_time
    )

    predictions = np.asarray(
        predictions
    ).ravel()

    # Convert SVM labels from -1/+1 to 0/1.
    if algorithm == "svm":
        predictions = np.where(
            predictions == 1, 1, 0
        )

    predictions = predictions.astype(int)

    metrics = calculate_metrics(
        y_test,
        predictions
    )

    confusion = save_confusion_matrix(
        y_test,
        predictions,
        representation,
        algorithm
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    # Save individual classification report.
    report_file = (
        OUTPUT_DIR
        / "classification_reports"
        / f"{representation}_{algorithm}_report.txt"
    )

    report_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(report_file, "w") as file:
        file.write(report)

    # Save individual predictions.
    prediction_df = pd.DataFrame({
        "feedback_id": df["feedback_id"],
        "feedback_text": df["feedback_text"],
        "true_label": y_test,
        "predicted_label": predictions,
        "correct": y_test == predictions
    })

    prediction_file = (
        OUTPUT_DIR
        / "predictions"
        / f"{representation}_{algorithm}_predictions.csv"
    )

    prediction_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_df.to_csv(
        prediction_file,
        index=False
    )

    result = {
        "representation": representation,
        "algorithm": algorithm,
        **metrics,
        "inference_time_seconds": inference_time,
        "confusion_matrix": confusion
    }

    print("\nMetrics:")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(np.array(confusion))

    print("\nClassification Report:")
    print(report)

    print(
        "Inference time:",
        round(inference_time, 6),
        "seconds"
    )

    return result, prediction_df


# ============================================================
# NEGATION ERROR ANALYSIS
# ============================================================

def perform_negation_analysis(all_predictions):

    combined = pd.concat(
        all_predictions,
        ignore_index=True
    )

    negation_pattern = (
        r"\bnot\b|\bno\b|\bnever\b|\bneither\b|"
        r"\bnor\b|\bcannot\b|\bcan't\b|\bcouldn't\b|"
        r"\bdidn't\b|\bdoesn't\b|\bdon't\b|"
        r"\bisn't\b|\bwasn't\b|\bweren't\b|"
        r"\bwouldn't\b|\bshouldn't\b|\bwon't\b|\bwithout\b"
    )

    combined["contains_negation"] = (
        combined["feedback_text"]
        .str.lower()
        .str.contains(negation_pattern, regex=True)
    )

    negation_examples = combined[
        (combined["contains_negation"])
        & (~combined["correct"])
    ].copy()

    negation_examples.to_csv(
        OUTPUT_DIR / "negation_error_analysis.csv",
        index=False
    )

    print("\n========== NEGATION ERROR ANALYSIS ==========")

    print(
        "Prediction records containing negation:",
        int(combined["contains_negation"].sum())
    )

    print(
        "Incorrect predictions containing negation:",
        len(negation_examples)
    )

    if len(negation_examples) > 0:

        print("\nIncorrect negation examples:")

        print(
            negation_examples[
                [
                    "representation",
                    "algorithm",
                    "feedback_text",
                    "true_label",
                    "predicted_label"
                ]
            ].head(15).to_string(index=False)
        )

    else:
        print(
            "No incorrect predictions were found among "
            "feedback records containing negation."
        )


# ============================================================
# COMPARISON VISUALIZATION
# ============================================================

def save_comparison_chart(results_df):

    metrics = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]

    for metric in metrics:

        pivot = results_df.pivot(
            index="representation",
            columns="algorithm",
            values=metric
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(10, 5)
        )

        ax.set_title(
            f"C7 Model Comparison - {metric.replace('_', ' ').title()}"
        )

        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_xlabel("Feature Representation")

        ax.set_ylim(0, 1.05)
        ax.legend(title="Algorithm")

        plt.xticks(rotation=15)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{metric}_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========== C7 FINAL EVALUATION ==========")

    df, test_data = load_test_data()

    results = []
    all_predictions = []

    for representation in REPRESENTATIONS:

        X_test, y_test = test_data[representation]

        for algorithm in ALGORITHMS:

            result, prediction_df = evaluate_one_model(
                df,
                representation,
                algorithm,
                X_test,
                y_test
            )

            results.append(result)

            prediction_df["representation"] = representation
            prediction_df["algorithm"] = algorithm

            all_predictions.append(prediction_df)

    # Consolidated metrics.
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "test_model_comparison.csv",
        index=False
    )

    # Save full evaluation summary.
    with open(
        OUTPUT_DIR / "evaluation_summary.json",
        "w"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # Save all predictions together.
    combined_predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    combined_predictions.to_csv(
        OUTPUT_DIR / "all_test_predictions.csv",
        index=False
    )

    # Negation analysis.
    perform_negation_analysis(all_predictions)

    # Comparison charts.
    save_comparison_chart(results_df)

    print("\n========== FINAL TEST COMPARISON ==========")

    print(
        results_df[
            [
                "representation",
                "algorithm",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "inference_time_seconds"
            ]
        ].to_string(index=False)
    )

    print("\nC7 final evaluation completed successfully.")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
