"""Day 30: tiny one-hidden-layer neural scorer (logistic output) trained by full-batch GD."""
import numpy as np


class TinyNet:
    def __init__(self, n_in, n_hidden=8, lr=0.3, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.5, (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, 0.5, n_hidden)
        self.b2 = 0.0
        self.lr = lr
        self.mu = None
        self.sd = None

    @staticmethod
    def _sig(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))

    def _forward(self, Z):
        H = np.tanh(Z @ self.W1 + self.b1)
        return H, self._sig(H @ self.W2 + self.b2)

    def fit(self, X, y, epochs=1500, class_weight=1.0):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mu, self.sd = X.mean(axis=0), X.std(axis=0) + 1e-9
        Z = (X - self.mu) / self.sd
        w = np.where(y == 1, class_weight, 1.0)
        for _ in range(epochs):
            H, p = self._forward(Z)
            d = (p - y) * w / len(y)
            gW2, gb2 = H.T @ d, d.sum()
            dH = np.outer(d, self.W2) * (1 - H ** 2)
            gW1, gb1 = Z.T @ dH, dH.sum(axis=0)
            self.W1 -= self.lr * gW1
            self.b1 -= self.lr * gb1
            self.W2 -= self.lr * gW2
            self.b2 -= self.lr * gb2
        return self

    def score(self, X):
        Z = (np.atleast_2d(np.asarray(X, float)) - self.mu) / self.sd
        return self._forward(Z)[1]
