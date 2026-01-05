"""Day 05: defuzzification methods from scratch."""
import numpy as np


def centroid(x, mu):
    s = mu.sum()
    return float((x * mu).sum() / s) if s > 0 else float(x.mean())


def bisector(x, mu):
    area = np.cumsum(mu)
    return float(x[np.searchsorted(area, area[-1] / 2.0)])


def _maxima(x, mu):
    return x[np.isclose(mu, mu.max())]


def mean_of_max(x, mu):
    return float(_maxima(x, mu).mean())


def smallest_of_max(x, mu):
    return float(_maxima(x, mu).min())


def largest_of_max(x, mu):
    return float(_maxima(x, mu).max())


def weighted_average(centers, strengths):
    centers, strengths = np.asarray(centers, float), np.asarray(strengths, float)
    return float((centers * strengths).sum() / (strengths.sum() + 1e-12))


def demo_set():
    x = np.linspace(0, 100, 1001)
    tri = lambda a, b, c: np.clip(np.minimum((x - a) / (b - a), (c - x) / (c - b)), 0, 1)
    low = np.minimum(0.3, tri(-30, 0, 50))
    mid = np.minimum(0.8, tri(30, 50, 70))
    high = np.minimum(0.5, tri(50, 80, 130))
    return x, np.maximum(np.maximum(low, mid), high)


if __name__ == "__main__":
    x, mu = demo_set()
    print("centroid     :", round(centroid(x, mu), 2))
    print("bisector     :", round(bisector(x, mu), 2))
    print("mean of max  :", round(mean_of_max(x, mu), 2))
    print("smallest max :", round(smallest_of_max(x, mu), 2))
    print("largest max  :", round(largest_of_max(x, mu), 2))
    print("weighted avg :", round(weighted_average([0, 50, 80], [0.3, 0.8, 0.5]), 2))
