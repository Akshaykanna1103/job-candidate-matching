
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.c6.neural_network import FeedForwardNeuralNetwork


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parents[2]

TEST_PATH = ROOT_DIR / "outputs/c4/ranked_candidates_test.csv"

C6_OUTPUT_DIR = ROOT_DIR / "outputs/c6"
C6_MODEL_DIR = ROOT_DIR / "outputs/models/c6"

C5_OUTPUT_DIR = ROOT_DIR / "outputs/c5"
C5_MODEL_DIR = ROOT_DIR / "outputs/c5"

C6_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "tfidf_similarity",
    "word2vec_similarity",
    "skill_jaccard",
    "skill_fuzzy"
]

TARGET = "label"
GROUP_COLUMNS = ["candidate_id", "jd_id"]


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {path}"
        )

    df = pd.read_csv(path)

    required_columns = FEATURES + [TARGET] + GROUP_COLUMNS

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing test columns: {missing}"
        )

    # Remove repeated ranking configurations.
    df = df.drop_duplicates(
        subset=GROUP_COLUMNS
    ).copy()

    df[FEATURES] = df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Missing or non-numeric test values found.")

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Test labels must contain only 0 and 1.")

    return df.reset_index(drop=True)


print("\n========== LOADING TEST DATA ==========")

test_df = load_test_data(TEST_PATH)

X_test_raw = test_df[FEATURES].to_numpy(dtype=float)
y_test = test_df[TARGET].to_numpy(dtype=int)

print("Test samples:", len(test_df))
print(
    "Test labels:",
    dict(zip(*np.unique(y_test, return_counts=True)))
)


# ============================================================
# LOAD SELECTED NEURAL NETWORK
# ============================================================

print("\n========== LOADING NEURAL NETWORK ==========")

nn_model_path = C6_MODEL_DIR / "best_nn_model.joblib"
nn_scaler_path = C6_MODEL_DIR / "nn_scaler.joblib"
nn_config_path = C6_OUTPUT_DIR / "best_nn_config.json"

for path in [nn_model_path, nn_scaler_path, nn_config_path]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

nn_model = joblib.load(nn_model_path)
nn_scaler = joblib.load(nn_scaler_path)

with open(nn_config_path, "r") as f:
    nn_config = json.load(f)

X_test_scaled = nn_scaler.transform(X_test_raw)

nn_predictions = nn_model.predict(X_test_scaled)
nn_probabilities = nn_model.predict_proba(X_test_scaled).ravel()

print("Loaded selected neural network.")
print("Selected configuration:")
print(json.dumps(nn_config, indent=4))


# ============================================================
# LOAD C5 SVM
# ============================================================

print("\n========== LOADING C5 SVM ==========")

svm_model_path = C5_MODEL_DIR / "best_svm_model.joblib"
svm_scaler_path = C5_MODEL_DIR / "svm_scaler.joblib"

for path in [svm_model_path, svm_scaler_path]:
    if not path.exists():
        raise FileNotFoundError(f"Required SVM file not found: {path}")

svm_model = joblib.load(svm_model_path)
svm_scaler = joblib.load(svm_scaler_path)

X_test_svm = svm_scaler.transform(X_test_raw)

# The scratch SVM uses -1 and +1 labels.
# Convert predictions to the common 0 and 1 format.
svm_raw_predictions = np.asarray(
    svm_model.predict(X_test_svm)
).ravel()

svm_predictions = np.where(
    svm_raw_predictions > 0,
    1,
    0
)

print("Loaded C5 scratch SVM model.")


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def calculate_metrics(y_true, predictions):

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision_macro": precision_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),
        "recall_macro": recall_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        )
    }


nn_metrics = calculate_metrics(
    y_test,
    nn_predictions
)

svm_metrics = calculate_metrics(
    y_test,
    svm_predictions
)


# ============================================================
# TRAINING TIME COMPARISON
# ============================================================

print("\n========== TRAINING TIME COMPARISON ==========")

# The selected NN training time was measured during training.
nn_training_time = float(
    nn_config["training_time_seconds"]
)

# Read the corrected C5 evaluation results.
svm_comparison_path = (
    C5_OUTPUT_DIR / "svm_model_comparison.csv"
)

if not svm_comparison_path.exists():
    raise FileNotFoundError(
        f"C5 model comparison not found: {svm_comparison_path}"
    )

svm_comparison_df = pd.read_csv(svm_comparison_path)

svm_row = svm_comparison_df[
    svm_comparison_df["model"] == "Scratch SVM L2"
]

if svm_row.empty:
    raise ValueError(
        "Scratch SVM L2 was not found in C5 comparison results."
    )

svm_training_time = float(
    svm_row.iloc[0]["training_time_seconds"]
)

print(f"Neural Network: {nn_training_time:.6f} seconds")
print(f"Scratch SVM L2: {svm_training_time:.6f} seconds")


# ============================================================
# FEATURE SCALING SENSITIVITY
# ============================================================

print("\n========== FEATURE SCALING SENSITIVITY ==========")

# Load the same training and validation datasets used in C6.
train_df = pd.read_csv(
    ROOT_DIR / "outputs/c4/ranked_candidates_train.csv"
)

val_df = pd.read_csv(
    ROOT_DIR / "outputs/c4/ranked_candidates_validation.csv"
)

train_df = train_df.drop_duplicates(
    subset=GROUP_COLUMNS
).reset_index(drop=True)

val_df = val_df.drop_duplicates(
    subset=GROUP_COLUMNS
).reset_index(drop=True)

X_train_raw = train_df[FEATURES].to_numpy(dtype=float)
y_train = train_df[TARGET].to_numpy(dtype=int)

X_val_raw = val_df[FEATURES].to_numpy(dtype=float)
y_val = val_df[TARGET].to_numpy(dtype=int)

# Use the selected configuration from validation tuning.
unscaled_model = FeedForwardNeuralNetwork(
    input_size=nn_config["input_size"],
    hidden_size=nn_config["hidden_size"],
    learning_rate=nn_config["learning_rate"],
    epochs=nn_config["epochs"],
    batch_size=nn_config["batch_size"],
    lambda_reg=nn_config["lambda_reg"],
    random_state=RANDOM_STATE
)

unscaled_start = time.perf_counter()

unscaled_model.fit(
    X_train_raw,
    y_train,
    X_val_raw,
    y_val
)

unscaled_training_time = (
    time.perf_counter() - unscaled_start
)

unscaled_predictions = unscaled_model.predict(
    X_test_raw
)

unscaled_metrics = calculate_metrics(
    y_test,
    unscaled_predictions
)

print("\nScaled NN Macro-F1:", round(nn_metrics["macro_f1"], 4))
print(
    "Unscaled NN Macro-F1:",
    round(unscaled_metrics["macro_f1"], 4)
)


# ============================================================
# MODEL COMPARISON
# ============================================================

comparison = pd.DataFrame([
    {
        "model": "Scratch SVM L2",
        **svm_metrics,
        "training_time_seconds": svm_training_time,
        "feature_scaling": "StandardScaler"
    },
    {
        "model": "Neural Network Scaled",
        **nn_metrics,
        "training_time_seconds": nn_training_time,
        "feature_scaling": "StandardScaler"
    },
    {
        "model": "Neural Network Unscaled",
        **unscaled_metrics,
        "training_time_seconds": unscaled_training_time,
        "feature_scaling": "No scaling"
    }
])

comparison.to_csv(
    C6_OUTPUT_DIR / "nn_svm_model_comparison.csv",
    index=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(comparison.to_string(index=False))


# ============================================================
# CONFUSION MATRICES
# ============================================================

model_predictions = {
    "SVM": svm_predictions,
    "NN Scaled": nn_predictions,
    "NN Unscaled": unscaled_predictions
}

for model_name, predictions in model_predictions.items():

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Shortlisted", "Shortlisted"],
        yticklabels=["Not Shortlisted", "Shortlisted"]
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title(f"{model_name} Confusion Matrix")

    plt.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        C6_OUTPUT_DIR / filename,
        dpi=300
    )

    plt.close()


# ============================================================
# CLASSIFICATION REPORTS
# ============================================================

report_path = (
    C6_OUTPUT_DIR / "nn_classification_reports.txt"
)

with open(report_path, "w") as f:

    for model_name, predictions in model_predictions.items():

        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[
                "Not Shortlisted",
                "Shortlisted"
            ],
            zero_division=0
        )

        f.write(f"\n{'=' * 60}\n")
        f.write(f"{model_name}\n")
        f.write(f"{'=' * 60}\n")
        f.write(report)
        f.write("\n")


# ============================================================
# TEST PREDICTIONS
# ============================================================

predictions_df = test_df[
    ["candidate_id", "jd_id", "candidate_family", "jd_family", TARGET]
].copy()

predictions_df["svm_prediction"] = svm_predictions
predictions_df["nn_prediction"] = nn_predictions
predictions_df["nn_probability"] = nn_probabilities
predictions_df["nn_unscaled_prediction"] = unscaled_predictions

predictions_df.to_csv(
    C6_OUTPUT_DIR / "nn_test_predictions.csv",
    index=False
)


# ============================================================
# OVERFITTING ANALYSIS
# ============================================================

history_path = C6_OUTPUT_DIR / "best_nn_history.json"

with open(history_path, "r") as f:
    history = json.load(f)

train_loss = history["train_loss"]
val_loss = history["val_loss"]

train_accuracy = history["train_accuracy"]
val_accuracy = history["val_accuracy"]

final_train_loss = float(train_loss[-1])
final_val_loss = float(val_loss[-1])

final_train_accuracy = float(train_accuracy[-1])
final_val_accuracy = float(val_accuracy[-1])

loss_gap = final_val_loss - final_train_loss
accuracy_gap = final_train_accuracy - final_val_accuracy

overfitting_summary = {
    "final_train_loss": final_train_loss,
    "final_validation_loss": final_val_loss,
    "validation_minus_training_loss": loss_gap,
    "final_train_accuracy": final_train_accuracy,
    "final_validation_accuracy": final_val_accuracy,
    "training_minus_validation_accuracy": accuracy_gap,
    "interpretation": (
        "Validation loss is higher than training loss."
        if loss_gap > 0
        else "Validation loss is not higher than training loss."
    )
}

with open(
    C6_OUTPUT_DIR / "nn_overfitting_analysis.json",
    "w"
) as f:
    json.dump(overfitting_summary, f, indent=4)


# ============================================================
# SAVE EVALUATION SUMMARY
# ============================================================

summary = {
    "test_samples": int(len(y_test)),
    "test_label_distribution": {
        str(k): int(v)
        for k, v in zip(
            *np.unique(y_test, return_counts=True)
        )
    },
    "selected_nn_configuration": nn_config,
    "test_metrics": {
        "scratch_svm_l2": {
            k: float(v) for k, v in svm_metrics.items()
        },
        "neural_network_scaled": {
            k: float(v) for k, v in nn_metrics.items()
        },
        "neural_network_unscaled": {
            k: float(v) for k, v in unscaled_metrics.items()
        }
    },
    "training_times_seconds": {
        "scratch_svm_l2": svm_training_time,
        "neural_network_scaled": nn_training_time,
        "neural_network_unscaled": unscaled_training_time
    },
    "overfitting_analysis": overfitting_summary
}

with open(
    C6_OUTPUT_DIR / "nn_evaluation_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n========== OVERFITTING ANALYSIS ==========")

print(f"Final Training Loss: {final_train_loss:.6f}")
print(f"Final Validation Loss: {final_val_loss:.6f}")

print(f"Final Training Accuracy: {final_train_accuracy:.4f}")
print(f"Final Validation Accuracy: {final_val_accuracy:.4f}")

print(f"Loss Gap: {loss_gap:.6f}")
print(f"Accuracy Gap: {accuracy_gap:.6f}")

print("\nC6 neural network evaluation completed successfully.")

print("\nGenerated files:")

for path in sorted(C6_OUTPUT_DIR.iterdir()):
    if path.is_file():
        print("-", path.name)
