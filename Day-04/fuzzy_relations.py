"""Day 04: fuzzy relations, composition and equivalence closure."""
import numpy as np


def cartesian(mu_a, mu_b):
    return np.minimum(np.asarray(mu_a, float)[:, None], np.asarray(mu_b, float)[None, :])


def max_min(R, S):
    R, S = np.asarray(R, float), np.asarray(S, float)
    return np.max(np.minimum(R[:, :, None], S[None, :, :]), axis=1)


def max_prod(R, S):
    R, S = np.asarray(R, float), np.asarray(S, float)
    return np.max(R[:, :, None] * S[None, :, :], axis=1)


def is_reflexive(R):
    return bool(np.allclose(np.diag(R), 1.0))


def is_symmetric(R):
    return bool(np.allclose(R, R.T))


def is_transitive(R):
    return bool(np.all(max_min(R, R) <= R + 1e-9))


def transitive_closure(R):
    T = np.asarray(R, float).copy()
    while True:
        N = np.maximum(T, max_min(T, T))
        if np.allclose(N, T):
            return N
        T = N


def lambda_cut_classes(R, lam):
    """Equivalence classes of the crisp relation R >= lambda."""
    n = R.shape[0]
    seen, classes = set(), []
    for i in range(n):
        if i in seen:
            continue
        cls = [j for j in range(n) if R[i, j] >= lam]
        classes.append(cls)
        seen.update(cls)
    return classes


if __name__ == "__main__":
    R = np.array([[1, .8, 0, .1, .2], [.8, 1, .4, 0, .9], [0, .4, 1, 0, 0],
                  [.1, 0, 0, 1, .5], [.2, .9, 0, .5, 1]])
    print("tolerance relation -> reflexive:", is_reflexive(R), "symmetric:", is_symmetric(R),
          "transitive:", is_transitive(R))
    E = transitive_closure(R)
    print("closure transitive:", is_transitive(E))
    print(np.round(E, 2))
    print("classes at lambda=0.8:", lambda_cut_classes(E, 0.8))
    print("A x B =\n", cartesian([0.3, 1.0, 0.6], [0.2, 0.9]))
