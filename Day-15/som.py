"""Day 15: Kohonen Self-Organizing Map."""
import numpy as np


class SOM:
    def __init__(self, rows, cols, dim, seed=0):
        self.rows, self.cols = rows, cols
        self.rng = np.random.default_rng(seed)
        self.W = self.rng.random((rows, cols, dim))
        self.grid = np.array([[(r, c) for c in range(cols)] for r in range(rows)], float)

    def bmu(self, x):
        d = ((self.W - x) ** 2).sum(axis=2)
        return np.unravel_index(np.argmin(d), d.shape)

    def fit(self, X, epochs=60, alpha0=0.5, sigma0=None):
        sigma0 = sigma0 or max(self.rows, self.cols) / 2.0
        T, t = epochs * len(X), 0
        for e in range(epochs):
            for x in X[self.rng.permutation(len(X))]:
                frac = t / T
                alpha = alpha0 * np.exp(-3 * frac)
                sigma = sigma0 * np.exp(-3 * frac) + 0.3
                b = np.array(self.bmu(x), float)
                h = np.exp(-((self.grid - b) ** 2).sum(axis=2) / (2 * sigma ** 2))
                self.W += alpha * h[:, :, None] * (x - self.W)
                t += 1
        return self

    def u_matrix(self):
        U = np.zeros((self.rows, self.cols))
        for r in range(self.rows):
            for c in range(self.cols):
                nb = [(r + dr, c + dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                      if 0 <= r + dr < self.rows and 0 <= c + dc < self.cols]
                U[r, c] = np.mean([np.linalg.norm(self.W[r, c] - self.W[a, b]) for a, b in nb])
        return U

    def quantization_error(self, X):
        return float(np.mean([np.linalg.norm(x - self.W[self.bmu(x)]) for x in X]))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(m, 0.05, (60, 2)) for m in ([0.2, 0.2], [0.8, 0.3], [0.5, 0.85])])
    som = SOM(8, 8, 2).fit(X, epochs=30)
    print("quantization error:", round(som.quantization_error(X), 4))
