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


"""GA crossover and mutation operators for binary, real and permutation encodings."""
import numpy as np


# ------------------------------------------------------------------ crossover
def single_point_crossover(p1, p2, rng):
    c = rng.integers(1, len(p1))
    return np.concatenate([p1[:c], p2[c:]]), np.concatenate([p2[:c], p1[c:]])


def two_point_crossover(p1, p2, rng):
    a, b = sorted(rng.choice(np.arange(1, len(p1)), 2, replace=False))
    c1, c2 = p1.copy(), p2.copy()
    c1[a:b], c2[a:b] = p2[a:b], p1[a:b]
    return c1, c2


def uniform_crossover(p1, p2, rng, p_swap=0.5):
    mask = rng.random(len(p1)) < p_swap
    return np.where(mask, p2, p1), np.where(mask, p1, p2)


def pmx_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.choice(np.arange(n + 1), 2, replace=False))

    def make(x, y):
        child = np.full(n, -1)
        child[a:b] = x[a:b]
        for i in range(a, b):
            v = y[i]
            if v in child[a:b]:
                continue
            pos = i
            while a <= pos < b:
                pos = int(np.where(y == x[pos])[0][0])
            child[pos] = v
        child[child == -1] = y[child == -1]
        return child

    return make(p1, p2), make(p2, p1)


def order_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.choice(np.arange(n + 1), 2, replace=False))

    def make(x, y):
        child = np.full(n, -1)
        child[a:b] = x[a:b]
        fill = [v for v in np.concatenate([y[b:], y[:b]]) if v not in child[a:b]]
        idx = list(range(b, n)) + list(range(0, a))
        for i, v in zip(idx, fill):
            child[i] = v
        return child

    return make(p1, p2), make(p2, p1)


def blend_crossover(p1, p2, rng, alpha=0.3):
    lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    d = hi - lo
    return (rng.uniform(lo - alpha * d, hi + alpha * d), rng.uniform(lo - alpha * d, hi + alpha * d))


# ------------------------------------------------------------------ mutation
def bitflip_mutation(c, rng, pm=0.02):
    flip = rng.random(len(c)) < pm
    return np.where(flip, 1 - c, c)


def swap_mutation(c, rng, pm=0.2):
    c = c.copy()
    if rng.random() < pm:
        i, j = rng.choice(len(c), 2, replace=False)
        c[i], c[j] = c[j], c[i]
    return c


def inversion_mutation(c, rng, pm=0.2):
    c = c.copy()
    if rng.random() < pm:
        i, j = sorted(rng.choice(len(c), 2, replace=False))
        c[i:j + 1] = c[i:j + 1][::-1]
    return c


def gaussian_mutation(c, rng, bounds, pm=0.2, sigma=0.1):
    bounds = np.asarray(bounds, float)
    mask = rng.random(len(c)) < pm
    step = rng.normal(0, sigma, len(c)) * (bounds[:, 1] - bounds[:, 0])
    return np.clip(np.where(mask, c + step, c), bounds[:, 0], bounds[:, 1])


# ------------------------------------------------------------------ elitism
def apply_elitism(pop, fitness, offspring, off_fitness, n_elite=2):
    """Replace the worst offspring with the best n_elite parents."""
    best = np.argsort(fitness)[-n_elite:]
    worst = np.argsort(off_fitness)[:n_elite]
    offspring = offspring.copy()
    off_fitness = off_fitness.copy()
    offspring[worst] = pop[best]
    off_fitness[worst] = fitness[best]
    return offspring, off_fitness


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    a, b = np.array([1, 2, 3, 4, 5, 6, 7, 8]), np.array([8, 6, 4, 2, 1, 3, 5, 7])
    for name, op in [("PMX", pmx_crossover), ("OX", order_crossover)]:
        c1, c2 = op(a, b, rng)
        print(name, c1, c2, "valid:", sorted(c1) == sorted(a) and sorted(c2) == sorted(a))
    x, y = np.array([1, 1, 1, 1, 0, 0]), np.array([0, 0, 0, 0, 1, 1])
    print("1pt", single_point_crossover(x, y, rng))
    print("2pt", two_point_crossover(x, y, rng))
    print("uni", uniform_crossover(x, y, rng))
    print("bitflip", bitflip_mutation(x, rng, 0.5), "swap", swap_mutation(a, rng, 1.0))
