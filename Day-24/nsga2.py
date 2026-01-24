"""Day 24: NSGA-II (fast non-dominated sorting + crowding distance), real-coded."""
import numpy as np


def dominates(a, b):
    return bool(np.all(a <= b) and np.any(a < b))


def fast_non_dominated_sort(F):
    n = len(F)
    S = [[] for _ in range(n)]
    cnt = np.zeros(n, int)
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(F[p], F[q]):
                S[p].append(q)
            elif dominates(F[q], F[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(F, front):
    d = np.zeros(len(front))
    Ff = F[front]
    for m in range(F.shape[1]):
        order = np.argsort(Ff[:, m])
        d[order[0]] = d[order[-1]] = np.inf
        span = Ff[order[-1], m] - Ff[order[0], m]
        if span == 0:
            continue
        for k in range(1, len(front) - 1):
            d[order[k]] += (Ff[order[k + 1], m] - Ff[order[k - 1], m]) / span
    return d


def sbx(p1, p2, rng, eta=15.0):
    u = rng.random(len(p1))
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    return 0.5 * ((1 + beta) * p1 + (1 - beta) * p2), 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)


def poly_mutation(x, rng, lo, hi, eta=20.0, pm=None):
    pm = pm or 1.0 / len(x)
    y = x.copy()
    for i in range(len(x)):
        if rng.random() < pm:
            u = rng.random()
            delta = (2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta + 1))
            y[i] = np.clip(x[i] + delta * (hi[i] - lo[i]), lo[i], hi[i])
    return y


def nsga2(objectives, bounds, pop=80, gens=150, seed=0):
    rng = np.random.default_rng(seed)
    b = np.asarray(bounds, float)
    lo, hi = b[:, 0], b[:, 1]
    P = rng.uniform(lo, hi, (pop, len(lo)))
    F = np.array([objectives(x) for x in P])
    for _ in range(gens):
        fronts = fast_non_dominated_sort(F)
        rank = np.zeros(pop, int)
        crowd = np.zeros(pop)
        for r, fr in enumerate(fronts):
            rank[fr] = r
            crowd[fr] = crowding_distance(F, fr)
        def pick():
            a, c = rng.integers(0, pop, 2)
            return a if (rank[a], -crowd[a]) < (rank[c], -crowd[c]) else c
        kids = []
        while len(kids) < pop:
            c1, c2 = sbx(P[pick()], P[pick()], rng)
            kids += [poly_mutation(np.clip(c1, lo, hi), rng, lo, hi), poly_mutation(np.clip(c2, lo, hi), rng, lo, hi)]
        kids = np.array(kids[:pop])
        KF = np.array([objectives(x) for x in kids])
        allP, allF = np.vstack([P, kids]), np.vstack([F, KF])
        chosen = []
        for fr in fast_non_dominated_sort(allF):
            if len(chosen) + len(fr) <= pop:
                chosen += fr
            else:
                cd = crowding_distance(allF, fr)
                chosen += [fr[i] for i in np.argsort(-cd)[:pop - len(chosen)]]
                break
        P, F = allP[chosen], allF[chosen]
    front = fast_non_dominated_sort(F)[0]
    return P[front], F[front]


if __name__ == "__main__":
    zdt1 = lambda x: np.array([x[0], (1 + 9 * x[1:].mean()) * (1 - np.sqrt(x[0] / (1 + 9 * x[1:].mean())))])
    X, F = nsga2(zdt1, [(0, 1)] * 6, pop=60, gens=100)
    print("Pareto points:", len(F))
    print(np.round(F[np.argsort(F[:, 0])][::6], 3))
