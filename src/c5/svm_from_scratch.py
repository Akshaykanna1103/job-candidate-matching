
import numpy as np


class LinearSVMFromScratch:
    """
    Linear SVM implemented using mini-batch subgradient descent.

    Supports:
    - Hinge loss
    - L2 regularisation
    - L1 regularisation
    - Mini-batch gradient updates
    - Loss tracking
    """

    def __init__(
        self,
        learning_rate=0.01,
        lambda_param=0.01,
        epochs=100,
        batch_size=32,
        regularization="l2",
        random_state=42
    ):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.epochs = epochs
        self.batch_size = batch_size
        self.regularization = regularization.lower()
        self.random_state = random_state

        if self.regularization not in ("l1", "l2"):
            raise ValueError("Regularization must be 'l1' or 'l2'.")

        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def _regularization_loss(self):
        if self.regularization == "l2":
            return (
                0.5
                * self.lambda_param
                * np.sum(self.weights ** 2)
            )

        return self.lambda_param * np.sum(np.abs(self.weights))

    def _regularization_gradient(self):
        if self.regularization == "l2":
            return self.lambda_param * self.weights

        return self.lambda_param * np.sign(self.weights)

    def _calculate_loss(self, X, y):
        scores = X @ self.weights + self.bias

        margins = 1 - y * scores

        hinge_loss = np.mean(np.maximum(0, margins))

        return hinge_loss + self._regularization_loss()

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of samples.")

        if not np.all(np.isin(y, [-1, 1])):
            raise ValueError("SVM labels must be -1 and +1.")

        n_samples, n_features = X.shape

        rng = np.random.default_rng(self.random_state)

        self.weights = np.zeros(n_features, dtype=np.float64)
        self.bias = 0.0
        self.loss_history = []

        for epoch in range(self.epochs):

            shuffled_indices = rng.permutation(n_samples)

            X_shuffled = X[shuffled_indices]
            y_shuffled = y[shuffled_indices]

            for start in range(0, n_samples, self.batch_size):

                end = start + self.batch_size

                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                batch_size_actual = len(X_batch)

                scores = X_batch @ self.weights + self.bias

                margins = y_batch * scores

                violating_mask = margins < 1

                X_violating = X_batch[violating_mask]
                y_violating = y_batch[violating_mask]

                # Gradient of hinge loss
                if len(y_violating) > 0:

                    hinge_gradient_w = -(
                        X_violating.T @ y_violating
                    ) / batch_size_actual

                    hinge_gradient_b = -np.sum(
                        y_violating
                    ) / batch_size_actual

                else:
                    hinge_gradient_w = np.zeros(n_features)
                    hinge_gradient_b = 0.0

                # Add regularisation gradient
                gradient_w = (
                    hinge_gradient_w
                    + self._regularization_gradient()
                )

                gradient_b = hinge_gradient_b

                # Gradient descent update
                self.weights -= (
                    self.learning_rate * gradient_w
                )

                self.bias -= (
                    self.learning_rate * gradient_b
                )

            epoch_loss = self._calculate_loss(X, y)

            self.loss_history.append(epoch_loss)

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)

        return X @ self.weights + self.bias

    def predict(self, X):
        scores = self.decision_function(X)

        return np.where(scores >= 0, 1, -1)

