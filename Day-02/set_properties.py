"""Day 02: FuzzySet class with support, core, height, alpha-cuts, normality."""
import numpy as np
from membership_functions import trimf, gaussmf


class FuzzySet:
    def __init__(self, x, mu, name="A"):
        self.x = np.asarray(x, float)
        self.mu = np.asarray(mu, float)
        self.name = name

    def support(self):
        s = self.x[self.mu > 0]
        return (float(s.min()), float(s.max())) if s.size else None

    def core(self):
        c = self.x[np.isclose(self.mu, 1.0)]
        return (float(c.min()), float(c.max())) if c.size else None

    def height(self):
        return float(self.mu.max())

    def is_normal(self):
        return bool(np.isclose(self.height(), 1.0))

    def alpha_cut(self, alpha, strong=False):
        mask = self.mu > alpha if strong else self.mu >= alpha
        return self.x[mask]

    def cardinality(self):
        return float(self.mu.sum())

    def is_convex(self):
        d = np.diff(self.mu)
        signs = np.sign(d[np.abs(d) > 1e-12])
        return bool(np.sum(np.diff(signs) < 0) <= 1)

    def summary(self):
        return {"name": self.name, "support": self.support(), "core": self.core(),
                "height": round(self.height(), 3), "normal": self.is_normal(),
                "convex": self.is_convex()}


if __name__ == "__main__":
    x = np.linspace(0, 40, 401)
    comfy = FuzzySet(x, trimf(x, 18, 23, 28), "comfortable")
    warm = FuzzySet(x, 0.8 * gaussmf(x, 30, 4), "warm (sub-normal)")
    for s in (comfy, warm):
        print(s.summary())
    for a in (0.25, 0.5, 0.75):
        cut = comfy.alpha_cut(a)
        print(f"alpha={a}: [{cut.min():.2f}, {cut.max():.2f}]")
