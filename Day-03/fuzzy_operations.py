"""Day 03: complements, t-norms, s-norms, and linguistic hedges."""
import numpy as np


def comp_standard(a):
    return 1.0 - np.asarray(a, float)


def comp_yager(a, w=2.0):
    return (1.0 - np.asarray(a, float) ** w) ** (1.0 / w)


def comp_sugeno(a, lam=1.0):
    a = np.asarray(a, float)
    return (1.0 - a) / (1.0 + lam * a)


def t_min(a, b):
    return np.minimum(a, b)


def t_prod(a, b):
    return np.asarray(a, float) * np.asarray(b, float)


def t_bounded(a, b):
    return np.maximum(0.0, np.asarray(a, float) + np.asarray(b, float) - 1.0)


def t_drastic(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(np.maximum(a, b) == 1.0, np.minimum(a, b), 0.0)


def t_hamacher(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a * b / (a + b - a * b + 1e-12)


def s_from_t(t_norm):
    """De Morgan dual: S(a,b) = 1 - T(1-a, 1-b)."""
    return lambda a, b: 1.0 - t_norm(1.0 - np.asarray(a, float), 1.0 - np.asarray(b, float))


S_NORMS = {"max": s_from_t(t_min), "algebraic_sum": s_from_t(t_prod),
           "bounded_sum": s_from_t(t_bounded), "drastic_sum": s_from_t(t_drastic)}
T_NORMS = {"min": t_min, "algebraic_product": t_prod, "bounded_product": t_bounded,
           "drastic_product": t_drastic, "hamacher": t_hamacher}

HEDGES = {
    "very": lambda m: np.asarray(m, float) ** 2,
    "extremely": lambda m: np.asarray(m, float) ** 3,
    "somewhat": lambda m: np.asarray(m, float) ** 0.5,
    "slightly": lambda m: np.asarray(m, float) ** (1 / 3),
    "not": lambda m: 1.0 - np.asarray(m, float),
}

if __name__ == "__main__":
    a = np.array([0.2, 0.5, 0.8, 1.0])
    b = np.array([0.6, 0.4, 0.9, 0.3])
    print("a =", a, " b =", b)
    for name, t in T_NORMS.items():
        print(f"T {name:18s}", np.round(t(a, b), 3))
    for name, s in S_NORMS.items():
        print(f"S {name:18s}", np.round(s(a, b), 3))
    for name, h in HEDGES.items():
        print(f"hedge {name:10s}", np.round(h(a), 3))
