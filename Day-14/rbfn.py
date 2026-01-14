"""Day 14: Radial Basis Function Network with K-Means centres and pseudoinverse output."""
import numpy as np


def kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        lab = d.argmin(axis=1)
        newC = np.array([X[lab == j].mean(axis=0) if np.any(lab == j) else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return C


class RBFN:
    def __init__(self, k=20, seed=0):
        self.k, self.seed = k, seed

    def _phi(self, X):
        d2 = ((X[:, None, :] - self.C[None, :, :]) ** 2).sum(axis=2)
        return np.hstack([np.exp(-d2 / (2 * self.sigma ** 2)), np.ones((len(X), 1))])

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.C = kmeans(X, self.k, seed=self.seed)
        dmax = max(np.linalg.norm(a - b) for a in self.C for b in self.C)
        self.sigma = dmax / np.sqrt(2 * self.k) + 1e-9
        self.w = np.linalg.pinv(self._phi(X)) @ np.asarray(y, float)
        return self

    def predict(self, X):
        return self._phi(np.asarray(X, float)) @ self.w


if __name__ == "__main__":
    x = np.linspace(-3, 3, 200)[:, None]
    y = np.sin(2 * x[:, 0]) * np.exp(-0.1 * x[:, 0] ** 2)
    for k in (3, 6, 12, 25):
        m = RBFN(k).fit(x, y)
        print(f"K={k:2d}  RMSE={np.sqrt(np.mean((m.predict(x) - y) ** 2)):.4f}")
