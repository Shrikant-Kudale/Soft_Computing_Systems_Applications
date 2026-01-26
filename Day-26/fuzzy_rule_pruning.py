"""Day 26: GA prunes a 7x7 zero-order TSK rule base (binary mask chromosome)."""
import numpy as np

K = 7


def make_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (n, 2))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + rng.normal(0, 0.05, n)
    return X, y


class RuleBase:
    def __init__(self, X, y):
        self.centers = np.linspace(-2, 2, K)
        self.sigma = 4.0 / (K - 1) * 0.6
        self.cons = np.zeros((K, K))
        W = self.activations(X)                                   # (N, K*K)
        for r in range(K * K):
            w = W[:, r]
            self.cons.flat[r] = (w * y).sum() / (w.sum() + 1e-9) if w.sum() > 1e-6 else y.mean()
        self.default = float(y.mean())

    def activations(self, X):
        a = np.exp(-0.5 * ((X[:, [0]] - self.centers[None, :]) / self.sigma) ** 2)
        b = np.exp(-0.5 * ((X[:, [1]] - self.centers[None, :]) / self.sigma) ** 2)
        return (a[:, :, None] * b[:, None, :]).reshape(len(X), -1)

    def predict(self, X, mask):
        W = self.activations(X) * mask[None, :]
        s = W.sum(axis=1)
        out = (W * self.cons.ravel()[None, :]).sum(axis=1) / np.where(s > 1e-6, s, 1.0)
        return np.where(s > 1e-3, out, self.default)


def fitness(mask, rb, X, y, lam=0.004):
    if mask.sum() == 0:
        return -1e9
    return -float(np.mean((rb.predict(X, mask) - y) ** 2)) - lam * mask.sum()


def evolve(rb, X, y, pop=60, gens=150, seed=0):
    rng = np.random.default_rng(seed)
    n = K * K
    P = (rng.random((pop, n)) < 0.7).astype(float)
    P[0] = 1.0
    f = np.array([fitness(m, rb, X, y) for m in P])
    for _ in range(gens):
        cand = rng.integers(0, pop, (pop, 3))
        par = P[cand[np.arange(pop), np.argmax(f[cand], axis=1)]]
        kids = par.copy()
        for i in range(0, pop - 1, 2):
            sw = rng.random(n) < 0.5
            kids[i], kids[i + 1] = np.where(sw, par[i + 1], par[i]), np.where(sw, par[i], par[i + 1])
        flip = rng.random(kids.shape) < 0.02
        kids = np.where(flip, 1 - kids, kids)
        kf = np.array([fitness(m, rb, X, y) for m in kids])
        kids[np.argmin(kf)], kf[np.argmin(kf)] = P[np.argmax(f)], f.max()
        P, f = kids, kf
    b = int(np.argmax(f))
    return P[b], f[b]


if __name__ == "__main__":
    X, y = make_data()
    rb = RuleBase(X, y)
    full = np.ones(K * K)
    mask, _ = evolve(rb, X, y)
    mse = lambda m: float(np.mean((rb.predict(X, m) - y) ** 2))
    print(f"Full rule base : {int(full.sum())} rules, MSE={mse(full):.4f}")
    print(f"Pruned (GA)    : {int(mask.sum())} rules, MSE={mse(mask):.4f}")
