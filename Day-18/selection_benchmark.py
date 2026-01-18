"""Day 18: compare selection pressure on the OneMax problem."""
import numpy as np
from chromosome_encodings import init_binary
from selection import roulette_selection, tournament_selection, rank_selection


def run(select, seed, pop=60, L=60, gens=60, pm=0.01):
    rng = np.random.default_rng(seed)
    P = init_binary(pop, L, rng)
    best_hist = []
    for _ in range(gens):
        f = P.sum(axis=1).astype(float)
        best_hist.append(f.max())
        parents = P[select(f, pop, rng)]
        cut = rng.integers(1, L, size=pop // 2)
        kids = parents.copy()
        for i, c in enumerate(cut):
            a, b = parents[2 * i].copy(), parents[2 * i + 1].copy()
            kids[2 * i, c:], kids[2 * i + 1, c:] = b[c:], a[c:]
        flip = rng.random(kids.shape) < pm
        P = np.where(flip, 1 - kids, kids)
    return best_hist


if __name__ == "__main__":
    for name, sel in [("roulette", roulette_selection), ("tournament", tournament_selection), ("rank", rank_selection)]:
        runs = np.array([run(sel, s) for s in range(10)])
        gens_to_55 = [int(np.argmax(r >= 55)) if (r >= 55).any() else -1 for r in runs]
        print(f"{name:10s} final best (mean)={runs[:, -1].mean():5.1f}  gens to reach 55: {gens_to_55}")
