"""Day 25: ANFIS (first-order Sugeno, Gaussian MFs, grid partition, hybrid learning).

Forward pass : consequent parameters by least squares (LSE).
Backward pass: premise parameters (centre, sigma) by gradient descent on the RMSE
               (gradient evaluated with central finite differences).
"""
import itertools
import numpy as np


class ANFIS:
    def __init__(self, n_inputs, n_mfs, x_min, x_max):
        self.n, self.m = n_inputs, n_mfs
        x_min, x_max = np.asarray(x_min, float), np.asarray(x_max, float)
        self.c = np.array([np.linspace(x_min[i], x_max[i], n_mfs) for i in range(n_inputs)])
        width = (x_max - x_min) / (n_mfs - 1) if n_mfs > 1 else (x_max - x_min)
        self.s = np.array([np.full(n_mfs, 0.6 * width[i]) for i in range(n_inputs)])
        self.rules = list(itertools.product(range(n_mfs), repeat=n_inputs))
        self.theta = np.zeros(len(self.rules) * (n_inputs + 1))

    # ---- layers 1-3
    def normalized_firing(self, X):
        N = len(X)
        w = np.ones((N, len(self.rules)))
        for k, combo in enumerate(self.rules):
            for i, j in enumerate(combo):
                w[:, k] *= np.exp(-0.5 * ((X[:, i] - self.c[i, j]) / self.s[i, j]) ** 2)
        return w / (w.sum(axis=1, keepdims=True) + 1e-12)

    # ---- layer 4 design matrix (for LSE)
    def design(self, X):
        wb = self.normalized_firing(X)
        Xa = np.hstack([X, np.ones((len(X), 1))])
        return np.hstack([wb[:, [k]] * Xa for k in range(len(self.rules))])

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return self.design(X) @ self.theta

    def rmse(self, X, y):
        return float(np.sqrt(np.mean((self.predict(X) - y) ** 2)))

    def _lse(self, X, y):
        self.theta, *_ = np.linalg.lstsq(self.design(X), y, rcond=None)

    def _premise_vector(self):
        return np.concatenate([self.c.ravel(), self.s.ravel()])

    def _set_premise(self, v):
        k = self.c.size
        self.c = v[:k].reshape(self.c.shape)
        self.s = np.maximum(v[k:].reshape(self.s.shape), 1e-3)

    def fit(self, X, y, epochs=30, lr=0.3, verbose=True):
        X, y = np.asarray(X, float), np.asarray(y, float)
        hist = []
        for e in range(epochs):
            self._lse(X, y)                                   # forward pass: LSE
            base = self.rmse(X, y)
            v = self._premise_vector()
            grad = np.zeros_like(v)
            eps = 1e-4
            for i in range(len(v)):                           # backward pass: gradient on premise params
                vp, vm = v.copy(), v.copy()
                vp[i] += eps
                vm[i] -= eps
                self._set_premise(vp)
                ep = self.rmse(X, y)
                self._set_premise(vm)
                em = self.rmse(X, y)
                grad[i] = (ep - em) / (2 * eps)
            self._set_premise(v - lr * grad / (np.linalg.norm(grad) + 1e-12))
            self._lse(X, y)
            hist.append(self.rmse(X, y))
            if verbose and (e + 1) % 5 == 0:
                print(f"epoch {e + 1:3d}  RMSE={hist[-1]:.4f}  (before premise step {base:.4f})")
        return hist


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (200, 2))
    y = np.sin(X[:, 0]) * np.cos(X[:, 1])
    model = ANFIS(2, 3, X.min(axis=0), X.max(axis=0))
    model.fit(X, y, epochs=10)
