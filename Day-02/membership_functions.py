"""Day 02: parametric membership functions (pure NumPy)."""
import numpy as np


def trimf(x, a, b, c):
    x = np.asarray(x, float)
    left = np.where(b > a, (x - a) / (b - a + 1e-12), (x >= a).astype(float))
    right = np.where(c > b, (c - x) / (c - b + 1e-12), (x <= c).astype(float))
    return np.clip(np.minimum(left, right), 0, 1)


def trapmf(x, a, b, c, d):
    x = np.asarray(x, float)
    left = np.where(b > a, (x - a) / (b - a + 1e-12), (x >= a).astype(float))
    right = np.where(d > c, (d - x) / (d - c + 1e-12), (x <= d).astype(float))
    return np.clip(np.minimum(left, right), 0, 1)


def gaussmf(x, m, s):
    x = np.asarray(x, float)
    return np.exp(-0.5 * ((x - m) / s) ** 2)


def gbellmf(x, a, b, c):
    x = np.asarray(x, float)
    return 1.0 / (1.0 + np.abs((x - c) / a) ** (2 * b))


def sigmf(x, a, c):
    x = np.asarray(x, float)
    return 1.0 / (1.0 + np.exp(-a * (x - c)))


if __name__ == "__main__":
    x = np.linspace(0, 40, 9)
    print("x       :", x)
    print("tri     :", np.round(trimf(x, 10, 20, 30), 3))
    print("trap    :", np.round(trapmf(x, 5, 15, 25, 35), 3))
    print("gauss   :", np.round(gaussmf(x, 20, 6), 3))
    print("bell    :", np.round(gbellmf(x, 8, 3, 20), 3))
    print("sigmoid :", np.round(sigmf(x, 0.4, 20), 3))
