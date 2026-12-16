
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score

from src.c5.svm_from_scratch import LinearSVMFromScratch


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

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

TARGET = "label"


# --------------------------------------------------
# 2. Load and deduplicate data
# --------------------------------------------------

def load_split(split_name):

    path = C4_DIR / f"ranked_candidates_{split_name}.csv"

    df = pd.read_csv(path)

    # Keep one row per candidate-JD pair.
    df = df.drop_duplicates(
        subset=["candidate_id", "jd_id"]
    ).copy()

    df = df.sort_values(
        ["candidate_id", "jd_id"]
    ).reset_index(drop=True)

    return df


train_df = load_split("train")
val_df = load_split("validation")


# --------------------------------------------------
# 3. Prepare features and labels
# --------------------------------------------------

X_train = train_df[FEATURES].to_numpy(dtype=np.float64)
X_val = val_df[FEATURES].to_numpy(dtype=np.float64)

# Convert labels from {0, 1} to {-1, +1}.
y_train = np.where(
    train_df[TARGET].to_numpy() == 1, 1, -1
)

y_val = np.where(
    val_df[TARGET].to_numpy() == 1, 1, -1
)


# --------------------------------------------------
# 4. Feature scaling
# --------------------------------------------------

# Fit scaler only on training data.
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# Apply the same transformation to validation.
X_val_scaled = scaler.transform(X_val)


# --------------------------------------------------
# 5. Hyperparameter experiments
# --------------------------------------------------

experiments = []

learning_rates = [0.001, 0.01, 0.05]
lambda_values = [0.001, 0.01, 0.1]
epoch_values = [100, 200]
batch_size = 32

best_model = None
best_f1 = -1
best_config = None

for learning_rate in learning_rates:

    for lambda_param in lambda_values:

        for epochs in epoch_values:

            model = LinearSVMFromScratch(
                learning_rate=learning_rate,
                lambda_param=lambda_param,
                epochs=epochs,
                batch_size=batch_size,
                regularization="l2",
                random_state=42
            )

            start_time = time.perf_counter()

            model.fit(X_train_scaled, y_train)

            training_time = time.perf_counter() - start_time

            predictions = model.predict(X_val_scaled)

            accuracy = accuracy_score(
                y_val, predictions
            )

            macro_f1 = f1_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            )

            experiment = {
                "learning_rate": learning_rate,
                "lambda": lambda_param,
                "epochs": epochs,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "training_time_seconds": training_time,
                "initial_loss": model.loss_history[0],
                "final_loss": model.loss_history[-1]
            }

            experiments.append(experiment)

            print(
                f"LR={learning_rate}, "
                f"Lambda={lambda_param}, "
                f"Epochs={epochs}, "
                f"Accuracy={accuracy:.4f}, "
                f"Macro-F1={macro_f1:.4f}"
            )

            # Select using validation macro-F1.
            if macro_f1 > best_f1:

                best_f1 = macro_f1
                best_model = model

                best_config = {
                    "learning_rate": learning_rate,
                    "lambda": lambda_param,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "regularization": "l2"
                }


# --------------------------------------------------
# 6. Save experiment results
# --------------------------------------------------

results_df = pd.DataFrame(experiments)

results_df = results_df.sort_values(
    "macro_f1",
    ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "svm_hyperparameter_results.csv",
    index=False
)


# --------------------------------------------------
# 7. Save best model and scaler
# --------------------------------------------------

joblib.dump(
    best_model,
    OUTPUT_DIR / "best_svm_model.joblib"
)

joblib.dump(
    scaler,
    OUTPUT_DIR / "svm_scaler.joblib"
)

with open(
    OUTPUT_DIR / "best_svm_config.json",
    "w"
) as file:

    json.dump(best_config, file, indent=4)


# --------------------------------------------------
# 8. Display best configuration
# --------------------------------------------------

print("\n========== BEST SVM CONFIGURATION ==========")

print(json.dumps(best_config, indent=4))

print(f"Best validation Macro-F1: {best_f1:.4f}")

print("\nSaved:")
print(OUTPUT_DIR / "svm_hyperparameter_results.csv")
print(OUTPUT_DIR / "best_svm_model.joblib")
print(OUTPUT_DIR / "svm_scaler.joblib")
print(OUTPUT_DIR / "best_svm_config.json")
