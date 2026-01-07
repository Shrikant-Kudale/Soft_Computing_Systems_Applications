"""Day 07: zero-order and first-order Takagi-Sugeno-Kang inference."""
import numpy as np


def gauss(x, c, s):
    return np.exp(-0.5 * ((x - c) / s) ** 2)


class SugenoFIS:
    """Single-input TSK system with Gaussian antecedents.

    order 0: y_r = q_r              order 1: y_r = p_r * x + q_r
    """

    def __init__(self, centers, sigmas, order=1):
        self.c = np.asarray(centers, float)
        self.s = np.asarray(sigmas, float)
        self.order = order
        self.p = np.zeros(len(self.c))
        self.q = np.zeros(len(self.c))

    def firing(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        w = gauss(x[:, None], self.c[None, :], self.s[None, :])
        return w / (w.sum(axis=1, keepdims=True) + 1e-12)

    def design(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        wb = self.firing(x)
        if self.order == 0:
            return wb
        return np.hstack([wb * x[:, None], wb])

    def fit(self, x, y):
        theta, *_ = np.linalg.lstsq(self.design(x), np.asarray(y, float), rcond=None)
        k = len(self.c)
        if self.order == 0:
            self.q = theta
        else:
            self.p, self.q = theta[:k], theta[k:]
        return self

    def predict(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        wb = self.firing(x)
        if self.order == 0:
            return wb @ self.q
        return np.sum(wb * (self.p[None, :] * x[:, None] + self.q[None, :]), axis=1)


if __name__ == "__main__":
    f = lambda x: np.sin(x) + 0.3 * np.cos(3 * x)
    x = np.linspace(0, 2 * np.pi, 200)
    y = f(x)
    for k in (3, 5, 8):
        centers = np.linspace(0, 2 * np.pi, k)
        sig = np.full(k, (2 * np.pi / k) * 0.6)
        for order in (0, 1):
            m = SugenoFIS(centers, sig, order).fit(x, y)
            rmse = np.sqrt(np.mean((m.predict(x) - y) ** 2))
            print(f"rules={k}  order={order}  RMSE={rmse:.4f}")
