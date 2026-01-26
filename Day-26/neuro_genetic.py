"""Day 26: GA evolves both the architecture (hidden units) and weights of a small NN."""
import numpy as np

MAX_H = 8


def make_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    y = ((X[:, 0] ** 2 + X[:, 1] ** 2) < 0.45).astype(float)      # circular class region
    return X, y


def unpack(g):
    h = int(np.clip(np.round(g[0]), 1, MAX_H))
    W1 = g[1:1 + 2 * MAX_H].reshape(2, MAX_H)
    b1 = g[1 + 2 * MAX_H:1 + 3 * MAX_H]
    W2 = g[1 + 3 * MAX_H:1 + 4 * MAX_H]
    b2 = g[1 + 4 * MAX_H]
    return h, W1, b1, W2, b2


def predict(g, X):
    h, W1, b1, W2, b2 = unpack(g)
    a = np.tanh(X @ W1[:, :h] + b1[:h])
    return 1.0 / (1.0 + np.exp(-np.clip(a @ W2[:h] + b2, -30, 30)))


def fitness(g, X, y, lam=0.004):
    acc = np.mean((predict(g, X) >= 0.5) == y)
    return acc - lam * unpack(g)[0]                              # accuracy minus complexity


def evolve(X, y, pop=80, gens=200, seed=0, n_elite=3):
    rng = np.random.default_rng(seed)
    L = 2 + 4 * MAX_H
    P = rng.normal(0, 1.0, (pop, L))
    P[:, 0] = rng.uniform(1, MAX_H, pop)
    f = np.array([fitness(g, X, y) for g in P])
    for _ in range(gens):
        cand = rng.integers(0, pop, (pop, 3))
        par = P[cand[np.arange(pop), np.argmax(f[cand], axis=1)]]
        kids = par.copy()
        for i in range(0, pop - 1, 2):
            a = rng.random(L)
            kids[i], kids[i + 1] = a * par[i] + (1 - a) * par[i + 1], a * par[i + 1] + (1 - a) * par[i]
        mut = rng.random(kids.shape) < 0.08
        kids = kids + mut * rng.normal(0, 0.4, kids.shape)
        kids[:, 0] = np.clip(kids[:, 0], 1, MAX_H)
        kf = np.array([fitness(g, X, y) for g in kids])
        e, w = np.argsort(-f)[:n_elite], np.argsort(kf)[:n_elite]
        kids[w], kf[w] = P[e], f[e]
        P, f = kids, kf
    b = int(np.argmax(f))
    return P[b], f[b]


if __name__ == "__main__":
    X, y = make_data()
    g, fit = evolve(X, y)
    h = unpack(g)[0]
    print(f"Evolved architecture: 2-{h}-1   accuracy = {np.mean((predict(g, X) >= 0.5) == y):.3f}")
