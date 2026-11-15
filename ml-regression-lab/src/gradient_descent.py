"""NumPy ile sıfırdan lineer regresyon (batch gradient descent).

Model:      y_hat = X w + b
Loss (MSE): L(w, b) = (1/n) * sum((y_hat - y)^2)
Gradyan:    dL/dw = (2/n) * X^T (y_hat - y)
            dL/db = (2/n) * sum(y_hat - y)
Güncelleme: w <- w - lr * dL/dw,  b <- b - lr * dL/db
"""

from __future__ import annotations

import numpy as np


def mse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean((y_pred - y_true) ** 2))


class StandardScalerNP:
    """Ortalama 0, standart sapma 1 olacak şekilde ölçekleme.

    Yalnızca eğitim verisine fit edilir; test verisi aynı parametrelerle dönüştürülür.
    """

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LinearRegressionGD:
    """Batch gradient descent ile eğitilen lineer regresyon.

    Args:
        learning_rate: Adım büyüklüğü. Çok küçükse yavaş öğrenir, çok büyükse ıraksar.
        n_iters: Maksimum iterasyon sayısı.
        tol: İki iterasyon arasındaki loss farkı bunun altına düşerse durur (None: kapalı).
    """

    def __init__(self, learning_rate: float = 0.01, n_iters: int = 1000, tol: float | None = None):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n, p = X.shape

        self.coef_ = np.zeros(p)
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
            if self.tol is not None and len(self.loss_history_) > 1:
                if abs(self.loss_history_[-2] - loss) < self.tol:
                    self.converged_ = True
                    break

            grad_w = (2.0 / n) * (X.T @ error)
            grad_b = (2.0 / n) * error.sum()
            self.coef_ -= self.learning_rate * grad_w
            self.intercept_ -= self.learning_rate * grad_b

        self.n_iter_ = len(self.loss_history_)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X @ self.coef_ + self.intercept_


def closed_form_ols(X, y):
    """Karşılaştırma için en küçük kareler çözümü (lstsq). (coef, intercept) döndürür."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    X_aug = np.column_stack([np.ones(len(X)), X])
    theta, *_ = np.linalg.lstsq(X_aug, np.asarray(y, dtype=float), rcond=None)
    return theta[1:], float(theta[0])
