"""Day 16: discrete Hopfield network (Hebbian storage, asynchronous recall)."""
import numpy as np


class Hopfield:
    def __init__(self, n):
        self.n = n
        self.W = np.zeros((n, n))

    def store(self, patterns):
        P = np.asarray(patterns, float)
        self.W = (P.T @ P) / self.n
        np.fill_diagonal(self.W, 0.0)
        return self

    def energy(self, s):
        return float(-0.5 * s @ self.W @ s)

    def recall(self, s0, max_sweeps=50, seed=0):
        rng = np.random.default_rng(seed)
        s = np.asarray(s0, float).copy()
        trace = [self.energy(s)]
        for _ in range(max_sweeps):
            changed = False
            for i in rng.permutation(self.n):
                new = 1.0 if self.W[i] @ s >= 0 else -1.0
                if new != s[i]:
                    s[i], changed = new, True
            trace.append(self.energy(s))
            if not changed:
                break
        return s, trace


def add_noise(s, frac, seed=0):
    rng = np.random.default_rng(seed)
    out = np.asarray(s, float).copy()
    flip = rng.choice(len(out), int(frac * len(out)), replace=False)
    out[flip] *= -1
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    pats = rng.choice([-1.0, 1.0], size=(3, 100))
    net = Hopfield(100).store(pats)
    noisy = add_noise(pats[0], 0.2)
    out, tr = net.recall(noisy)
    print("recovered:", bool(np.array_equal(out, pats[0])), " energy:", round(tr[0], 2), "->", round(tr[-1], 2))
