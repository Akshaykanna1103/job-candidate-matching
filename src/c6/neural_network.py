
import numpy as np


class FeedForwardNeuralNetwork:
    """
    Two-layer feed-forward neural network.

    Architecture:
        Input -> Hidden (ReLU) -> Output (Sigmoid)

    Loss:
        Binary Cross Entropy + L2 regularisation

    Optimisation:
        Mini-batch Gradient Descent with Backpropagation
    """

    def __init__(
        self,
        input_size=4,
        hidden_size=16,
        learning_rate=0.01,
        epochs=200,
        batch_size=32,
        lambda_reg=0.001,
        random_state=42
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.lambda_reg = lambda_reg
        self.random_state = random_state

        self.rng = np.random.default_rng(random_state)

        # He initialisation for ReLU hidden layer
        self.W1 = self.rng.normal(
            0,
            np.sqrt(2 / input_size),
            (input_size, hidden_size)
        )
        self.b1 = np.zeros((1, hidden_size))

        # Xavier initialisation for sigmoid output layer
        self.W2 = self.rng.normal(
            0,
            np.sqrt(1 / hidden_size),
            (hidden_size, 1)
        )
        self.b2 = np.zeros((1, 1))

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_accuracy": [],
            "val_accuracy": []
        }

    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def forward_propagation(self, X):
        # Hidden layer
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = self.relu(self.Z1)

        # Output layer
        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.sigmoid(self.Z2)

        return self.A2

    def compute_loss(self, y_true, y_pred):
        epsilon = 1e-12
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        # Binary cross-entropy
        bce = -np.mean(
            y_true * np.log(y_pred)
            + (1 - y_true) * np.log(1 - y_pred)
        )

        # L2 regularisation
        regularisation = (
            self.lambda_reg / 2
        ) * (
            np.sum(self.W1 ** 2)
            + np.sum(self.W2 ** 2)
        )

        return bce + regularisation

    def compute_accuracy(self, y_true, y_pred):
        predictions = (y_pred >= 0.5).astype(int)
        return np.mean(predictions == y_true)

    def backpropagation(self, X, y):
        m = X.shape[0]

        # Output layer gradients
        dZ2 = (self.A2 - y) / m

        dW2 = (
            self.A1.T @ dZ2
            + self.lambda_reg * self.W2
        )
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # Propagate error to hidden layer
        dA1 = dZ2 @ self.W2.T

        # Derivative of ReLU
        dZ1 = dA1 * (self.Z1 > 0)

        # Hidden layer gradients
        dW1 = (
            X.T @ dZ1
            + self.lambda_reg * self.W1
        )
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # Gradient descent updates
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2

        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float).reshape(-1, 1)

        if X_val is not None:
            X_val = np.asarray(X_val, dtype=float)
            y_val = np.asarray(y_val, dtype=float).reshape(-1, 1)

        if X_train.ndim != 2 or X_train.shape[1] != self.input_size:
            raise ValueError(
                f"Expected training features with {self.input_size} columns."
            )

        if len(X_train) != len(y_train):
            raise ValueError("Training features and labels have different lengths.")

        if not np.isin(y_train, [0, 1]).all():
            raise ValueError("Labels must contain only 0 and 1.")

        if X_val is not None:
            if len(X_val) != len(y_val):
                raise ValueError("Validation features and labels have different lengths.")

            if X_val.shape[1] != self.input_size:
                raise ValueError("Validation feature count does not match input_size.")

        n_samples = X_train.shape[0]

        for epoch in range(self.epochs):

            # Shuffle training samples
            indices = self.rng.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            # Mini-batch gradient descent
            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size

                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                self.forward_propagation(X_batch)
                self.backpropagation(X_batch, y_batch)

            # Record training metrics
            train_predictions = self.forward_propagation(X_train)

            train_loss = self.compute_loss(
                y_train, train_predictions
            )
            train_accuracy = self.compute_accuracy(
                y_train, train_predictions
            )

            self.history["train_loss"].append(float(train_loss))
            self.history["train_accuracy"].append(float(train_accuracy))

            # Record validation metrics
            if X_val is not None:
                val_predictions = self.forward_propagation(X_val)

                val_loss = self.compute_loss(
                    y_val, val_predictions
                )
                val_accuracy = self.compute_accuracy(
                    y_val, val_predictions
                )

                self.history["val_loss"].append(float(val_loss))
                self.history["val_accuracy"].append(float(val_accuracy))

            if (epoch + 1) % 20 == 0:
                message = (
                    f"Epoch {epoch + 1}/{self.epochs} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Train Accuracy: {train_accuracy:.4f}"
                )

                if X_val is not None:
                    message += (
                        f" | Val Loss: {val_loss:.4f}"
                        f" | Val Accuracy: {val_accuracy:.4f}"
                    )

                print(message)

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return self.forward_propagation(X)

    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int).ravel()
