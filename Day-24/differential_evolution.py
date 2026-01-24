"""Day 24: Differential Evolution (DE/rand/1/bin and DE/best/1/bin)."""
import numpy as np


def differential_evolution(f, bounds, pop=40, iters=200, F=0.6, CR=0.8, strategy="rand1", seed=0):
    rng = np.random.default_rng(seed)
    b = np.asarray(bounds, float)
    lo, hi, d = b[:, 0], b[:, 1], len(b)
    X = rng.uniform(lo, hi, (pop, d))
    fx = np.array([f(x) for x in X])
    hist = []
    for _ in range(iters):
        best = X[np.argmin(fx)]
        for i in range(pop):
            r = rng.choice([k for k in range(pop) if k != i], 3, replace=False)
            base = X[r[0]] if strategy == "rand1" else best
            v = np.clip(base + F * (X[r[1]] - X[r[2]]), lo, hi)       # mutation
            jr = rng.integers(d)
            u = np.where((rng.random(d) <= CR) | (np.arange(d) == jr), v, X[i])   # binomial crossover
            fu = f(u)
            if fu <= fx[i]:                                            # greedy selection
                X[i], fx[i] = u, fu
        hist.append(float(fx.min()))
    k = int(np.argmin(fx))
    return X[k], float(fx[k]), hist


if __name__ == "__main__":
    rosen = lambda x: float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))
    for s in ("rand1", "best1"):
        x, fx, _ = differential_evolution(rosen, [(-2, 2)] * 4, strategy=s, iters=400)
        print(s, np.round(x, 3), f"{fx:.2e}")
