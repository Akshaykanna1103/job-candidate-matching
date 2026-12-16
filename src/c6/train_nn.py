
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.preprocessing import StandardScaler

from src.c6.neural_network import FeedForwardNeuralNetwork


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT_DIR / "outputs/c4/ranked_candidates_train.csv"
VAL_PATH = ROOT_DIR / "outputs/c4/ranked_candidates_validation.csv"

OUTPUT_DIR = ROOT_DIR / "outputs/c6"
MODEL_DIR = ROOT_DIR / "outputs/models/c6"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "tfidf_similarity",
    "word2vec_similarity",
    "skill_jaccard",
    "skill_fuzzy"
]

TARGET = "label"
GROUP_COLUMNS = ["candidate_id", "jd_id"]


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_dataset(path, dataset_name):

    if not path.exists():
        raise FileNotFoundError(f"{dataset_name} dataset not found: {path}")

    df = pd.read_csv(path)

    required_columns = FEATURES + [TARGET] + GROUP_COLUMNS

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {dataset_name}: {missing}"
        )

    # Each candidate-JD pair appears in multiple ranking configurations.
    # Remove duplicates before neural network training.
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
        raise ValueError(
            f"Missing or non-numeric values found in {dataset_name}."
        )

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError(
            f"{dataset_name} labels must contain only 0 and 1."
        )

    return df.reset_index(drop=True)


print("\n========== LOADING DATA ==========")

train_df = load_dataset(TRAIN_PATH, "Training")
val_df = load_dataset(VAL_PATH, "Validation")

X_train_raw = train_df[FEATURES].to_numpy(dtype=float)
y_train = train_df[TARGET].to_numpy(dtype=int)

X_val_raw = val_df[FEATURES].to_numpy(dtype=float)
y_val = val_df[TARGET].to_numpy(dtype=int)

print(f"Training samples: {len(X_train_raw)}")
print(f"Validation samples: {len(X_val_raw)}")

print("Training labels:", dict(zip(
    *np.unique(y_train, return_counts=True)
)))

print("Validation labels:", dict(zip(
    *np.unique(y_val, return_counts=True)
)))


# ============================================================
# FEATURE SCALING
# ============================================================

# Fit scaler only on training data to prevent data leakage.
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train_raw)
X_val = scaler.transform(X_val_raw)

joblib.dump(
    scaler,
    MODEL_DIR / "nn_scaler.joblib"
)


# ============================================================
# HYPERPARAMETER TUNING
# ============================================================

HIDDEN_SIZES = [8, 16, 32]
LEARNING_RATES = [0.001, 0.01]
EPOCH_OPTIONS = [100, 200]

BATCH_SIZE = 32
LAMBDA_REG = 0.001

results = []
best_model = None
best_config = None
best_score = -1
best_training_time = None
best_history = None

experiment_number = 0
total_experiments = (
    len(HIDDEN_SIZES)
    * len(LEARNING_RATES)
    * len(EPOCH_OPTIONS)
)


print("\n========== HYPERPARAMETER TUNING ==========")

for hidden_size in HIDDEN_SIZES:

    for learning_rate in LEARNING_RATES:

        for epochs in EPOCH_OPTIONS:

            experiment_number += 1

            print(
                f"\nExperiment {experiment_number}/{total_experiments}"
            )

            print(
                f"Hidden size={hidden_size}, "
                f"Learning rate={learning_rate}, "
                f"Epochs={epochs}"
            )

            model = FeedForwardNeuralNetwork(
                input_size=len(FEATURES),
                hidden_size=hidden_size,
                learning_rate=learning_rate,
                epochs=epochs,
                batch_size=BATCH_SIZE,
                lambda_reg=LAMBDA_REG,
                random_state=RANDOM_STATE
            )

            start_time = time.perf_counter()

            model.fit(
                X_train,
                y_train,
                X_val,
                y_val
            )

            training_time = time.perf_counter() - start_time

            val_predictions = model.predict(X_val)

            accuracy = accuracy_score(
                y_val,
                val_predictions
            )

            precision = precision_score(
                y_val,
                val_predictions,
                average="macro",
                zero_division=0
            )

            recall = recall_score(
                y_val,
                val_predictions,
                average="macro",
                zero_division=0
            )

            macro_f1 = f1_score(
                y_val,
                val_predictions,
                average="macro",
                zero_division=0
            )

            result = {
                "hidden_size": hidden_size,
                "learning_rate": learning_rate,
                "epochs": epochs,
                "batch_size": BATCH_SIZE,
                "lambda_reg": LAMBDA_REG,
                "accuracy": accuracy,
                "precision_macro": precision,
                "recall_macro": recall,
                "macro_f1": macro_f1,
                "training_time_seconds": training_time
            }

            results.append(result)

            print(
                f"Validation Accuracy: {accuracy:.4f} | "
                f"Macro-F1: {macro_f1:.4f} | "
                f"Training Time: {training_time:.4f}s"
            )

            # Select using validation Macro-F1.
            if macro_f1 > best_score:

                best_score = macro_f1
                best_model = model
                best_history = model.history.copy()
                best_training_time = training_time

                best_config = {
                    "input_size": len(FEATURES),
                    "hidden_size": hidden_size,
                    "learning_rate": learning_rate,
                    "epochs": epochs,
                    "batch_size": BATCH_SIZE,
                    "lambda_reg": LAMBDA_REG,
                    "random_state": RANDOM_STATE,
                    "selected_metric": "validation_macro_f1",
                    "best_validation_macro_f1": float(macro_f1),
                    "training_time_seconds": float(training_time),
                    "features": FEATURES
                }


# ============================================================
# SAVE HYPERPARAMETER RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="macro_f1",
    ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "nn_hyperparameter_results.csv",
    index=False
)

with open(
    OUTPUT_DIR / "best_nn_config.json",
    "w"
) as f:
    json.dump(best_config, f, indent=4)


# ============================================================
# SAVE BEST MODEL
# ============================================================

joblib.dump(
    best_model,
    MODEL_DIR / "best_nn_model.joblib"
)

with open(
    OUTPUT_DIR / "best_nn_history.json",
    "w"
) as f:
    json.dump(best_history, f, indent=4)


# ============================================================
# LEARNING CURVES
# ============================================================

epochs_range = range(
    1,
    len(best_history["train_loss"]) + 1
)

# Loss curve
plt.figure(figsize=(9, 5))

plt.plot(
    epochs_range,
    best_history["train_loss"],
    label="Training Loss"
)

plt.plot(
    epochs_range,
    best_history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epochs")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Neural Network Learning Curve - Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "nn_loss_curve.png",
    dpi=300
)

plt.close()


# Accuracy curve
plt.figure(figsize=(9, 5))

plt.plot(
    epochs_range,
    best_history["train_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    epochs_range,
    best_history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Neural Network Learning Curve - Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "nn_accuracy_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# TRAINING SUMMARY
# ============================================================

summary = {
    "training_samples": int(len(X_train)),
    "validation_samples": int(len(X_val)),
    "features": FEATURES,
    "selected_configuration": best_config,
    "best_validation_metrics": {
        "accuracy": float(
            results_df.iloc[0]["accuracy"]
        ),
        "precision_macro": float(
            results_df.iloc[0]["precision_macro"]
        ),
        "recall_macro": float(
            results_df.iloc[0]["recall_macro"]
        ),
        "macro_f1": float(best_score)
    },
    "training_time_seconds": float(best_training_time),
    "number_of_experiments": total_experiments
}

with open(
    OUTPUT_DIR / "nn_training_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n========== BEST NEURAL NETWORK CONFIGURATION ==========")

print(json.dumps(best_config, indent=4))

print("\n========== HYPERPARAMETER RESULTS ==========")

print(results_df.to_string(index=False))

print("\n========== BEST VALIDATION RESULT ==========")

print(f"Accuracy: {summary['best_validation_metrics']['accuracy']:.4f}")
print(f"Macro-F1: {best_score:.4f}")
print(f"Training time: {best_training_time:.4f} seconds")

print("\nC6 neural network training completed successfully.")

print("\nGenerated files:")

for path in sorted(OUTPUT_DIR.iterdir()):
    if path.is_file():
        print("-", path.name)

print("\nSaved model:")
print("-", MODEL_DIR / "best_nn_model.joblib")
print("-", MODEL_DIR / "nn_scaler.joblib")
