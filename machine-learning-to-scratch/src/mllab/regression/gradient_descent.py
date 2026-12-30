"""Linear regression written from scratch with NumPy.

scikit-learn solves ordinary least squares directly. This module instead walks
downhill on the loss surface, which is what makes the same ideas transfer to
models that have no closed-form solution.

Model
    ``y_hat = X w + b``

Loss (mean squared error)
    ``L(w, b) = (1/n) * sum((y_hat - y)^2)``

Gradients
    ``dL/dw = (2/n) * X.T @ (y_hat - y)``
    ``dL/db = (2/n) * sum(y_hat - y)``

Update, with learning rate ``eta``
    ``w <- w - eta * dL/dw``
    ``b <- b - eta * dL/db``

The tests in ``tests/test_gradient_descent.py`` check this implementation
against both the closed-form solution and scikit-learn.
"""

from __future__ import annotations

import numpy as np


def mse(y_true, y_pred) -> float:
    """Mean squared error, the loss this module minimises.

    Args:
        y_true: Observed values.
        y_pred: Predicted values.

    Returns:
        The average squared error.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_pred - y_true) ** 2))


class StandardScalerNP:
    """Centre each feature at zero and scale it to unit standard deviation.

    Statistics come from the training data only; the same numbers are then
    applied to the test data. Fitting on everything first would leak information
    about the test set into training.
    """

    def fit(self, X) -> StandardScalerNP:
        """Learn the mean and standard deviation of each column."""
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0  # constant column: leave it unchanged
        return self

    def transform(self, X) -> np.ndarray:
        """Apply the stored statistics to new data."""
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X) -> np.ndarray:
        """Fit on ``X`` and return the transformed version of it."""
        return self.fit(X).transform(X)


class LinearRegressionGD:
    """Linear regression trained with batch gradient descent.

    "Batch" means every iteration uses all rows to compute one gradient.

    Args:
        learning_rate: Step size. Too small and training crawls; too large and
            the updates overshoot and the loss diverges.
        n_iters: Maximum number of iterations.
        tol: Stop once the loss improves by less than this between two
            iterations. ``None`` disables early stopping.

    Attributes:
        coef_: Fitted coefficients, one per feature.
        intercept_: Fitted intercept.
        loss_history_: Training loss recorded at every iteration.
        n_iter_: Number of iterations actually run.
        converged_: Whether training stopped because of ``tol``.
        diverged_: Whether the loss blew up, which means ``learning_rate`` is
            too large for this data.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iters: int = 1_000,
        tol: float | None = None,
    ) -> None:
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.tol = tol

    @staticmethod
    def _as_matrix(X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return X.reshape(-1, 1) if X.ndim == 1 else X

    def fit(self, X, y) -> LinearRegressionGD:
        """Run gradient descent and store the fitted parameters.

        Args:
            X: Feature matrix of shape ``(n_samples, n_features)``.
            y: Target vector of length ``n_samples``.

        Returns:
            The fitted estimator, so calls can be chained.
        """
        X = self._as_matrix(X)
        y = np.asarray(y, dtype=float).ravel()
        n_samples, n_features = X.shape

        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0
        self.loss_history_: list[float] = []
        self.converged_ = False
        self.diverged_ = False

        for _ in range(self.n_iters):
            error = X @ self.coef_ + self.intercept_ - y
            loss = float(np.mean(error**2))
            self.loss_history_.append(loss)

            if not np.isfinite(loss) or loss > 1e12:
                self.diverged_ = True
                break
            improvement = (
                abs(self.loss_history_[-2] - loss) if len(self.loss_history_) > 1 else np.inf
            )
            if self.tol is not None and improvement < self.tol:
                self.converged_ = True
                break

            gradient_w = (2.0 / n_samples) * (X.T @ error)
            gradient_b = (2.0 / n_samples) * error.sum()
            self.coef_ -= self.learning_rate * gradient_w
            self.intercept_ -= self.learning_rate * gradient_b

        self.n_iter_ = len(self.loss_history_)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict with the fitted parameters.

        Args:
            X: Feature matrix.

        Returns:
            Predicted values.
        """
        return self._as_matrix(X) @ self.coef_ + self.intercept_


def closed_form_ols(X, y) -> tuple[np.ndarray, float]:
    """Solve ordinary least squares directly, for comparison.

    Args:
        X: Feature matrix.
        y: Target vector.

    Returns:
        ``(coefficients, intercept)``.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    X_augmented = np.column_stack([np.ones(len(X)), X])
    theta, *_ = np.linalg.lstsq(X_augmented, np.asarray(y, dtype=float), rcond=None)
    return theta[1:], float(theta[0])
