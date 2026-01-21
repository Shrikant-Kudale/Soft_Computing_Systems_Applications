"""Day 21: weekly employee shift roster via GA. Shifts: 0=Off 1=Morning 2=Evening 3=Night."""
import numpy as np

EMP, DAYS = 8, 7
MIN_COVER = {1: 2, 2: 2, 3: 1}
NAMES = {0: "OFF", 1: "MOR", 2: "EVE", 3: "NIG"}


def penalty(g):
    S = g.reshape(EMP, DAYS)
    p = 0
    for d in range(DAYS):
        for s, need in MIN_COVER.items():
            p += 10 * max(0, need - int((S[:, d] == s).sum()))
    for e in range(EMP):
        row = S[e]
        p += 8 * max(0, int((row > 0).sum()) - 5)                 # max 5 working days
        p += 3 * max(0, 2 - int((row == 0).sum()))                # at least 2 days off
        for d in range(DAYS - 1):
            if row[d] == 3 and row[d + 1] == 1:                   # night -> morning forbidden
                p += 12
            if row[d] == 3 and row[d + 1] == 2:
                p += 4
        p += 2 * max(0, int((row == 3).sum()) - 2)                # fatigue: max 2 nights
    return p


def evolve(pop=120, gens=500, seed=1, pm=0.02, n_elite=4):
    rng = np.random.default_rng(seed)
    n = EMP * DAYS
    P = rng.integers(0, 4, (pop, n))
    c = np.array([penalty(x) for x in P])
    for g in range(gens):
        cand = rng.integers(0, pop, (pop, 3))
        par = P[cand[np.arange(pop), np.argmin(c[cand], axis=1)]]
        kids = par.copy()
        for i in range(0, pop - 1, 2):
            cut = rng.integers(1, EMP) * DAYS                    # cross at employee boundaries
            kids[i, cut:], kids[i + 1, cut:] = par[i + 1, cut:], par[i, cut:]
        mut = rng.random(kids.shape) < pm
        kids = np.where(mut, rng.integers(0, 4, kids.shape), kids)
        kc = np.array([penalty(x) for x in kids])
        e, w = np.argsort(c)[:n_elite], np.argsort(-kc)[:n_elite]
        kids[w], kc[w] = P[e], c[e]
        P, c = kids, kc
        if c.min() == 0:
            break
    b = int(np.argmin(c))
    return P[b].reshape(EMP, DAYS), int(c[b])


if __name__ == "__main__":
    roster, pen = evolve()
    print("penalty:", pen)
    print("      " + "  ".join(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]))
    for e, row in enumerate(roster):
        print(f"E{e + 1:<4d} " + "  ".join(NAMES[int(v)] for v in row))
