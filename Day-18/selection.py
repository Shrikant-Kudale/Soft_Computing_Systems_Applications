"""GA selection operators (each returns indices of selected parents)."""
import numpy as np


def roulette_selection(fitness, k, rng):
    f = np.asarray(fitness, float)
    f = f - min(f.min(), 0.0)
    p = f / f.sum() if f.sum() > 0 else np.full(len(f), 1.0 / len(f))
    return rng.choice(len(f), size=k, p=p)


def tournament_selection(fitness, k, rng, size=3):
    f = np.asarray(fitness, float)
    cand = rng.integers(0, len(f), size=(k, size))
    return cand[np.arange(k), np.argmax(f[cand], axis=1)]


def rank_selection(fitness, k, rng, pressure=1.7):
    f = np.asarray(fitness, float)
    n = len(f)
    ranks = np.empty(n)
    ranks[np.argsort(f)] = np.arange(n)
    p = (2 - pressure) / n + 2 * ranks * (pressure - 1) / (n * (n - 1))
    return rng.choice(n, size=k, p=p / p.sum())


def stochastic_universal_sampling(fitness, k, rng):
    f = np.asarray(fitness, float)
    f = f - min(f.min(), 0.0)
    cum = np.cumsum(f / f.sum())
    start = rng.uniform(0, 1.0 / k)
    return np.searchsorted(cum, start + np.arange(k) / k)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    fit = np.array([1, 2, 3, 5, 8, 13, 21, 34.0])
    for name, op in [("roulette", roulette_selection), ("tournament", tournament_selection),
                     ("rank", rank_selection), ("SUS", stochastic_universal_sampling)]:
        idx = op(fit, 2000, rng)
        print(f"{name:10s} mean fitness of selected = {fit[idx].mean():.2f}")
