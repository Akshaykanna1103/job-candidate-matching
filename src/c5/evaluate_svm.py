
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.c5.svm_from_scratch import LinearSVMFromScratch


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

C4_DIR = ROOT / "outputs" / "c4"
OUTPUT_DIR = ROOT / "outputs" / "c5"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "tfidf_similarity",
    "word2vec_similarity",
    "skill_jaccard",
    "skill_fuzzy"
]

RANDOM_STATE = 42


# ============================================================
# 2. LOAD AND DEDUPLICATE DATA
# ============================================================

def load_split(split_name):

    path = C4_DIR / f"ranked_candidates_{split_name}.csv"

    df = pd.read_csv(path)

    # Remove repeated ranking configurations.
    df = df.drop_duplicates(
        subset=["candidate_id", "jd_id"]
    ).copy()

    df = df.sort_values(
        ["candidate_id", "jd_id"]
    ).reset_index(drop=True)

    # Validate that every candidate-JD pair is unique.
    assert not df.duplicated(
        subset=["candidate_id", "jd_id"]
    ).any()

    # Check missing values.
    if df[FEATURES].isnull().any().any():
        raise ValueError(
            f"Missing feature values found in {split_name} data."
        )

    return df


train_df = load_split("train")
test_df = load_split("test")

X_train = train_df[FEATURES].to_numpy(dtype=np.float64)
X_test = test_df[FEATURES].to_numpy(dtype=np.float64)

y_train_binary = train_df["label"].to_numpy(dtype=int)
y_test_binary = test_df["label"].to_numpy(dtype=int)

# Validate binary labels.
if not np.all(np.isin(y_train_binary, [0, 1])):
    raise ValueError("Training labels must be 0 or 1.")

if not np.all(np.isin(y_test_binary, [0, 1])):
    raise ValueError("Test labels must be 0 or 1.")

# Scratch SVM uses -1 and +1.
y_train_svm = np.where(y_train_binary == 1, 1, -1)

# sklearn LinearSVC will use the same -1 and +1 labels.
y_test_svm = np.where(y_test_binary == 1, 1, -1)


print("\n========== DATASET INFORMATION ==========")

print("Training pairs:", len(train_df))
print("Test pairs:", len(test_df))

print("Training labels:", 
      dict(zip(*np.unique(y_train_binary, return_counts=True))))

print("Test labels:",
      dict(zip(*np.unique(y_test_binary, return_counts=True))))


# ============================================================
# 3. LOAD TRAINING SCALER AND TRANSFORM FEATURES
# ============================================================

scaler = joblib.load(
    OUTPUT_DIR / "svm_scaler.joblib"
)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ============================================================
# 4. LOAD BEST SVM CONFIGURATION
# ============================================================

with open(
    OUTPUT_DIR / "best_svm_config.json"
) as file:

    best_config = json.load(file)


print("\n========== SELECTED SVM CONFIGURATION ==========")

print(json.dumps(best_config, indent=4))


# ============================================================
# 5. TRAIN SCRATCH SVM L2 AND MEASURE TRAINING TIME
# ============================================================

l2_model = LinearSVMFromScratch(
    learning_rate=best_config["learning_rate"],
    lambda_param=best_config["lambda"],
    epochs=best_config["epochs"],
    batch_size=best_config["batch_size"],
    regularization="l2",
    random_state=RANDOM_STATE
)

start = time.perf_counter()

l2_model.fit(
    X_train_scaled,
    y_train_svm
)

l2_training_time = time.perf_counter() - start

l2_predictions = l2_model.predict(X_test_scaled)

l2_predictions_binary = (
    l2_predictions == 1
).astype(int)


# ============================================================
# 6. TRAIN SCRATCH SVM L1
# ============================================================

l1_model = LinearSVMFromScratch(
    learning_rate=best_config["learning_rate"],
    lambda_param=best_config["lambda"],
    epochs=best_config["epochs"],
    batch_size=best_config["batch_size"],
    regularization="l1",
    random_state=RANDOM_STATE
)

start = time.perf_counter()

l1_model.fit(
    X_train_scaled,
    y_train_svm
)

l1_training_time = time.perf_counter() - start

l1_predictions = l1_model.predict(X_test_scaled)

l1_predictions_binary = (
    l1_predictions == 1
).astype(int)


# ============================================================
# 7. PLOT L2 LOSS CURVE
# ============================================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(l2_model.loss_history) + 1),
    l2_model.loss_history,
    label="L2 Regularisation"
)

plt.xlabel("Epoch")
plt.ylabel("Objective Loss")

plt.title("Scratch SVM - L2 Training Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "l2_loss_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# 8. COMPARE L1 AND L2 LOSS CURVES
# ============================================================

plt.figure(figsize=(9, 5))

plt.plot(
    l1_model.loss_history,
    label="L1 Regularisation"
)

plt.plot(
    l2_model.loss_history,
    label="L2 Regularisation"
)

plt.xlabel("Epoch")
plt.ylabel("Objective Loss")

plt.title("Scratch SVM - L1 vs L2 Regularisation")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "l1_vs_l2_loss_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# 9. TRAIN SCIKIT-LEARN LINEARSVC
# ============================================================

linear_svc = LinearSVC(
    C=1.0,
    max_iter=10000,
    random_state=RANDOM_STATE
)

start = time.perf_counter()

linear_svc.fit(
    X_train_scaled,
    y_train_svm
)

sklearn_training_time = time.perf_counter() - start

sklearn_predictions = linear_svc.predict(X_test_scaled)

sklearn_predictions_binary = (
    sklearn_predictions == 1
).astype(int)


# ============================================================
# 10. EVALUATION FUNCTION
# ============================================================

def calculate_metrics(y_true, predictions, model_name, training_time):

    return {
        "model": model_name,

        "accuracy": accuracy_score(
            y_true,
            predictions
        ),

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
        ),

        "training_time_seconds": training_time
    }


# ============================================================
# 11. COMPARE ALL THREE MODELS
# ============================================================

comparison = []

comparison.append(
    calculate_metrics(
        y_test_binary,
        l2_predictions_binary,
        "Scratch SVM L2",
        l2_training_time
    )
)

comparison.append(
    calculate_metrics(
        y_test_binary,
        l1_predictions_binary,
        "Scratch SVM L1",
        l1_training_time
    )
)

comparison.append(
    calculate_metrics(
        y_test_binary,
        sklearn_predictions_binary,
        "Sklearn LinearSVC",
        sklearn_training_time
    )
)

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    OUTPUT_DIR / "svm_model_comparison.csv",
    index=False
)

print("\n========== FINAL SVM MODEL COMPARISON ==========")

print(
    comparison_df.round(6).to_string(index=False)
)


# ============================================================
# 12. CONFUSION MATRIX - SCRATCH SVM L2
# ============================================================

cm = confusion_matrix(
    y_test_binary,
    l2_predictions_binary,
    labels=[0, 1]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Not Relevant",
        "Relevant"
    ]
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Scratch SVM L2 - Test Confusion Matrix")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "svm_confusion_matrix.png",
    dpi=300
)

plt.close()


# ============================================================
# 13. SAVE CLASSIFICATION REPORTS
# ============================================================

model_predictions = {
    "Scratch SVM L2": l2_predictions_binary,
    "Scratch SVM L1": l1_predictions_binary,
    "Sklearn LinearSVC": sklearn_predictions_binary
}

with open(
    OUTPUT_DIR / "svm_classification_reports.txt",
    "w"
) as file:

    for model_name, predictions in model_predictions.items():

        file.write(
            f"\n========== {model_name} ==========\n"
        )

        file.write(
            classification_report(
                y_test_binary,
                predictions,
                labels=[0, 1],
                target_names=[
                    "Not Relevant",
                    "Relevant"
                ],
                zero_division=0
            )
        )


# ============================================================
# 14. SAVE TEST PREDICTIONS
# ============================================================

prediction_df = test_df[
    ["candidate_id", "jd_id", "label"]
].copy()

prediction_df["l2_prediction"] = l2_predictions_binary
prediction_df["l1_prediction"] = l1_predictions_binary
prediction_df["sklearn_prediction"] = sklearn_predictions_binary

prediction_df.to_csv(
    OUTPUT_DIR / "svm_test_predictions.csv",
    index=False
)


# ============================================================
# 15. SAVE TRAINING TIME AND LOSS INFORMATION
# ============================================================

training_summary = {
    "scratch_svm_l2": {
        "training_time_seconds": l2_training_time,
        "initial_loss": float(l2_model.loss_history[0]),
        "final_loss": float(l2_model.loss_history[-1])
    },

    "scratch_svm_l1": {
        "training_time_seconds": l1_training_time,
        "initial_loss": float(l1_model.loss_history[0]),
        "final_loss": float(l1_model.loss_history[-1])
    },

    "sklearn_linear_svc": {
        "training_time_seconds": sklearn_training_time
    }
}

with open(
    OUTPUT_DIR / "svm_training_summary.json",
    "w"
) as file:

    json.dump(
        training_summary,
        file,
        indent=4
    )


# ============================================================
# 16. FINAL OUTPUT
# ============================================================

print("\n========== TRAINING TIME ==========")

print(
    f"Scratch SVM L2: {l2_training_time:.6f} seconds"
)

print(
    f"Scratch SVM L1: {l1_training_time:.6f} seconds"
)

print(
    f"Sklearn LinearSVC: {sklearn_training_time:.6f} seconds"
)

print("\n========== LOSS SUMMARY ==========")

print(
    f"L2 Initial Loss: {l2_model.loss_history[0]:.6f}"
)

print(
    f"L2 Final Loss: {l2_model.loss_history[-1]:.6f}"
)

print(
    f"L1 Initial Loss: {l1_model.loss_history[0]:.6f}"
)

print(
    f"L1 Final Loss: {l1_model.loss_history[-1]:.6f}"
)

print("\nC5 SVM evaluation completed successfully.")

print("\nGenerated files:")

for path in sorted(OUTPUT_DIR.iterdir()):

    if path.is_file():

        print("-", path.name)
