"""Day 05: fuzzification strategies."""
import numpy as np


def tri(x, a, b, c):
    x = np.asarray(x, float)
    left = np.where(b > a, (x - a) / (b - a + 1e-12), (x >= a).astype(float))
    right = np.where(c > b, (c - x) / (c - b + 1e-12), (x <= c).astype(float))
    return np.clip(np.minimum(left, right), 0, 1)


TERMS = {"low": (0, 0, 50), "medium": (25, 50, 75), "high": (50, 100, 100)}


def singleton_fuzzify(value):
    """Crisp measurement: read the membership of each linguistic term."""
    return {k: float(tri(value, *p)) for k, p in TERMS.items()}


def gaussian_fuzzify(value, sigma, grid=None):
    """Non-singleton fuzzification: the reading is a Gaussian fuzzy number; the
    membership of a term is sup_x min(sensor(x), term(x))."""
    grid = np.linspace(0, 100, 1001) if grid is None else grid
    sensor = np.exp(-0.5 * ((grid - value) / sigma) ** 2)
    return {k: float(np.max(np.minimum(sensor, tri(grid, *p)))) for k, p in TERMS.items()}


if __name__ == "__main__":
    for v in (10, 40, 62, 95):
        print(v, "singleton:", {k: round(m, 2) for k, m in singleton_fuzzify(v).items()})
        print(v, "gaussian :", {k: round(m, 2) for k, m in gaussian_fuzzify(v, 8).items()})
