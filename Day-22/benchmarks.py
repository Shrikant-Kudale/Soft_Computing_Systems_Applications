"""Standard continuous test functions (minimisation)."""
import numpy as np


def sphere(x):
    return float(np.sum(np.asarray(x) ** 2))


def rastrigin(x):
    x = np.asarray(x)
    return float(10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def ackley(x):
    x = np.asarray(x)
    n = len(x)
    return float(-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / n)) - np.exp(np.sum(np.cos(2 * np.pi * x)) / n) + 20 + np.e)


def himmelblau(x):
    return float((x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2)


SUITE = {
    "sphere": (sphere, [(-5.12, 5.12)] * 5),
    "rastrigin": (rastrigin, [(-5.12, 5.12)] * 5),
    "ackley": (ackley, [(-32, 32)] * 5),
    "himmelblau": (himmelblau, [(-6, 6)] * 2),
}
