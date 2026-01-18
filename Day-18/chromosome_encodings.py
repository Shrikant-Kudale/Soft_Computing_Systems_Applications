"""Day 18: binary, real-valued and permutation chromosome encodings + fitness scaling."""
import numpy as np


def init_binary(pop, length, rng):
    return rng.integers(0, 2, size=(pop, length))


def decode_binary(chrom, lo, hi):
    """Map a bit-string to a real number in [lo, hi]."""
    L = len(chrom)
    val = int("".join(str(int(b)) for b in chrom), 2)
    return lo + (hi - lo) * val / (2 ** L - 1)


def gray_to_binary(g):
    b = np.array(g).copy()
    for i in range(1, len(b)):
        b[i] = b[i - 1] ^ g[i]
    return b


def init_real(pop, bounds, rng):
    bounds = np.asarray(bounds, float)
    return rng.uniform(bounds[:, 0], bounds[:, 1], size=(pop, len(bounds)))


def init_permutation(pop, n, rng):
    return np.array([rng.permutation(n) for _ in range(pop)])


def linear_scaling(f, c=2.0):
    """f' = a f + b with f'_avg = f_avg and f'_max = c * f_avg."""
    f = np.asarray(f, float)
    avg, mx = f.mean(), f.max()
    if np.isclose(mx, avg):
        return f.copy()
    a = (c - 1.0) * avg / (mx - avg)
    b = avg * (1.0 - a)
    return np.maximum(a * f + b, 0.0)


def sigma_truncation(f, c=2.0):
    f = np.asarray(f, float)
    return np.maximum(f - (f.mean() - c * f.std()), 0.0)


def rank_scaling(f, s=1.7):
    """Linear ranking: probability weights from rank only (worst rank = 0)."""
    f = np.asarray(f, float)
    n = len(f)
    ranks = np.empty(n)
    ranks[np.argsort(f)] = np.arange(n)
    return (2 - s) / n + 2 * ranks * (s - 1) / (n * (n - 1))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    bits = init_binary(3, 10, rng)
    print("binary ->", [round(decode_binary(c, -5, 5), 3) for c in bits])
    print("real   ->", np.round(init_real(2, [(-5, 5), (0, 1)], rng), 3).tolist())
    print("perm   ->", init_permutation(2, 6, rng).tolist())
    f = np.array([1.0, 2.0, 3.0, 4.0, 40.0])
    print("linear scaled:", np.round(linear_scaling(f), 2))
    print("sigma trunc  :", np.round(sigma_truncation(f), 2))
    print("rank weights :", np.round(rank_scaling(f), 3), "sum =", round(rank_scaling(f).sum(), 3))
