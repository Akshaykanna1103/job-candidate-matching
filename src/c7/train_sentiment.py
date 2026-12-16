
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.c5.svm_from_scratch import LinearSVMFromScratch
from src.c6.neural_network import FeedForwardNeuralNetwork


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = ROOT_DIR / "outputs/c7/features"
OUTPUT_DIR = ROOT_DIR / "outputs/c7/models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPRESENTATIONS = [
    "tfidf",
    "word2vec_mean",
    "word2vec_tfidf_weighted"
]

RANDOM_STATE = 42

# SVM tuning
SVM_LEARNING_RATES = [0.001, 0.01]
SVM_LAMBDAS = [0.001, 0.01]
SVM_EPOCHS = [100, 200]

# Neural network tuning
NN_HIDDEN_SIZES = [8, 16]
NN_LEARNING_RATES = [0.001, 0.01]
NN_EPOCHS = [100, 200]

BATCH_SIZE = 32


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(representation):

    directory = FEATURE_DIR / representation

    X_train = np.load(directory / "X_train.npy")
    X_validation = np.load(directory / "X_validation.npy")

    y_train = np.load(directory / "y_train.npy")
    y_validation = np.load(directory / "y_validation.npy")

    # Final test data is deliberately not loaded here.
    return X_train, X_validation, y_train, y_validation


# ============================================================
# SCALING
# ============================================================

def scale_features(X_train, X_validation):

    scaler = StandardScaler()

    # Fit only on training data.
    X_train_scaled = scaler.fit_transform(X_train)
    X_validation_scaled = scaler.transform(X_validation)

    return (
        X_train_scaled.astype(np.float64),
        X_validation_scaled.astype(np.float64),
        scaler
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, predictions):

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, predictions,
                average="macro",
                zero_division=0
            )
        )
    }


# ============================================================
# TRAIN AND TUNE SVM
# ============================================================

def train_svm(
    representation,
    X_train,
    X_validation,
    y_train,
    y_validation,
    scaler
):

    print(f"\n========== SVM: {representation} ==========")

    y_train_svm = np.where(y_train == 1, 1, -1)

    results = []
    best_model = None
    best_score = -1
    best_config = None
    best_time = None

    for learning_rate in SVM_LEARNING_RATES:

        for lambda_param in SVM_LAMBDAS:

            for epochs in SVM_EPOCHS:

                model = LinearSVMFromScratch(
                    learning_rate=learning_rate,
                    lambda_param=lambda_param,
                    epochs=epochs,
                    batch_size=BATCH_SIZE,
                    regularization="l2",
                    random_state=RANDOM_STATE
                )

                start_time = time.perf_counter()

                model.fit(
                    X_train,
                    y_train_svm
                )

                training_time = (
                    time.perf_counter() - start_time
                )

                predictions = model.predict(
                    X_validation
                )

                # Convert SVM predictions back to 0/1.
                predictions = np.where(
                    predictions == 1, 1, 0
                )

                metrics = calculate_metrics(
                    y_validation,
                    predictions
                )

                config = {
                    "learning_rate": learning_rate,
                    "lambda_param": lambda_param,
                    "epochs": epochs,
                    "batch_size": BATCH_SIZE,
                    "regularization": "l2"
                }

                results.append({
                    **config,
                    **metrics,
                    "training_time_seconds": training_time
                })

                print(
                    f"LR={learning_rate}, "
                    f"Lambda={lambda_param}, "
                    f"Epochs={epochs}, "
                    f"Macro-F1={metrics['macro_f1']:.4f}"
                )

                if metrics["macro_f1"] > best_score:

                    best_score = metrics["macro_f1"]
                    best_model = model
                    best_config = config
                    best_time = training_time

    model_dir = OUTPUT_DIR / representation / "svm"
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        best_model,
        model_dir / "best_model.joblib"
    )

    joblib.dump(
        scaler,
        model_dir / "scaler.joblib"
    )

    with open(model_dir / "best_config.json", "w") as file:
        json.dump({
            "representation": representation,
            "algorithm": "Linear SVM from scratch",
            "best_config": best_config,
            "validation_macro_f1": best_score,
            "training_time_seconds": best_time
        }, file, indent=4)

    pd.DataFrame(results).to_csv(
        model_dir / "hyperparameter_results.csv",
        index=False
    )

    return {
        "representation": representation,
        "algorithm": "SVM",
        "best_config": best_config,
        "validation_metrics": calculate_metrics(
            y_validation,
            np.where(
                best_model.predict(X_validation) == 1, 1, 0
            )
        ),
        "training_time_seconds": best_time
    }


# ============================================================
# TRAIN AND TUNE NEURAL NETWORK
# ============================================================

def train_neural_network(
    representation,
    X_train,
    X_validation,
    y_train,
    y_validation,
    scaler
):

    print(
        f"\n========== NEURAL NETWORK: {representation} =========="
    )

    results = []

    best_model = None
    best_score = -1
    best_config = None
    best_time = None

    for hidden_size in NN_HIDDEN_SIZES:

        for learning_rate in NN_LEARNING_RATES:

            for epochs in NN_EPOCHS:

                model = FeedForwardNeuralNetwork(
                    input_size=X_train.shape[1],
                    hidden_size=hidden_size,
                    learning_rate=learning_rate,
                    epochs=epochs,
                    batch_size=BATCH_SIZE,
                    lambda_reg=0.001,
                    random_state=RANDOM_STATE
                )

                start_time = time.perf_counter()

                model.fit(
                    X_train,
                    y_train,
                    X_validation,
                    y_validation
                )

                training_time = (
                    time.perf_counter() - start_time
                )

                predictions = model.predict(
                    X_validation
                )

                metrics = calculate_metrics(
                    y_validation,
                    predictions
                )

                config = {
                    "hidden_size": hidden_size,
                    "learning_rate": learning_rate,
                    "epochs": epochs,
                    "batch_size": BATCH_SIZE,
                    "lambda_reg": 0.001
                }

                results.append({
                    **config,
                    **metrics,
                    "training_time_seconds": training_time
                })

                print(
                    f"Hidden={hidden_size}, "
                    f"LR={learning_rate}, "
                    f"Epochs={epochs}, "
                    f"Macro-F1={metrics['macro_f1']:.4f}"
                )

                if metrics["macro_f1"] > best_score:

                    best_score = metrics["macro_f1"]
                    best_model = model
                    best_config = config
                    best_time = training_time

    model_dir = OUTPUT_DIR / representation / "neural_network"
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        best_model,
        model_dir / "best_model.joblib"
    )

    joblib.dump(
        scaler,
        model_dir / "scaler.joblib"
    )

    with open(model_dir / "best_config.json", "w") as file:
        json.dump({
            "representation": representation,
            "algorithm": "Feed-forward neural network from scratch",
            "best_config": best_config,
            "validation_macro_f1": best_score,
            "training_time_seconds": best_time
        }, file, indent=4)

    with open(model_dir / "training_history.json", "w") as file:
        json.dump(
            best_model.history,
            file,
            indent=4
        )

    pd.DataFrame(results).to_csv(
        model_dir / "hyperparameter_results.csv",
        index=False
    )

    return {
        "representation": representation,
        "algorithm": "Neural Network",
        "best_config": best_config,
        "validation_metrics": calculate_metrics(
            y_validation,
            best_model.predict(X_validation)
        ),
        "training_time_seconds": best_time
    }


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():

    print("\n========== C7 SENTIMENT MODEL TRAINING ==========")

    all_results = []

    for representation in REPRESENTATIONS:

        print("\n\n########################################")
        print("REPRESENTATION:", representation)
        print("########################################")

        (
            X_train,
            X_validation,
            y_train,
            y_validation
        ) = load_features(representation)

        # Each representation gets its own scaler.
        (
            X_train_scaled,
            X_validation_scaled,
            scaler
        ) = scale_features(
            X_train,
            X_validation
        )

        print("Training shape:", X_train_scaled.shape)
        print("Validation shape:", X_validation_scaled.shape)

        svm_result = train_svm(
            representation,
            X_train_scaled,
            X_validation_scaled,
            y_train,
            y_validation,
            scaler
        )

        nn_result = train_neural_network(
            representation,
            X_train_scaled,
            X_validation_scaled,
            y_train,
            y_validation,
            scaler
        )

        all_results.extend([
            svm_result,
            nn_result
        ])

    # Consolidated validation comparison.
    comparison_rows = []

    for result in all_results:

        comparison_rows.append({
            "representation": result["representation"],
            "algorithm": result["algorithm"],
            **result["validation_metrics"],
            "training_time_seconds": result["training_time_seconds"],
            "best_config": json.dumps(result["best_config"])
        })

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_df.to_csv(
        OUTPUT_DIR / "validation_model_comparison.csv",
        index=False
    )

    with open(OUTPUT_DIR / "training_summary.json", "w") as file:
        json.dump(
            all_results,
            file,
            indent=4
        )

    print("\n========== VALIDATION MODEL COMPARISON ==========")

    print(
        comparison_df[
            [
                "representation",
                "algorithm",
                "accuracy",
                "precision",
                "recall",
                "macro_f1",
                "training_time_seconds"
            ]
        ].to_string(index=False)
    )

    print("\nC7 model training completed successfully.")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
