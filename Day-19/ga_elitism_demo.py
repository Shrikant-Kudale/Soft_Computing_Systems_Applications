"""Day 19: real-coded GA with BLX crossover, Gaussian mutation and elitism on Rastrigin."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.ga import tournament_selection, blend_crossover, gaussian_mutation, apply_elitism


def rastrigin(x):
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


def run(n_elite, seed=0, pop=60, dim=5, gens=150):
    rng = np.random.default_rng(seed)
    bounds = np.array([[-5.12, 5.12]] * dim)
    P = rng.uniform(bounds[:, 0], bounds[:, 1], (pop, dim))
    fit = np.array([-rastrigin(x) for x in P])
    best = []
    for _ in range(gens):
        idx = tournament_selection(fit, pop, rng, 3)
        kids = []
        for i in range(0, pop, 2):
            c1, c2 = blend_crossover(P[idx[i]], P[idx[(i + 1) % pop]], rng)
            kids += [gaussian_mutation(np.clip(c1, bounds[:, 0], bounds[:, 1]), rng, bounds),
                     gaussian_mutation(np.clip(c2, bounds[:, 0], bounds[:, 1]), rng, bounds)]
        kids = np.array(kids[:pop])
        kfit = np.array([-rastrigin(x) for x in kids])
        if n_elite > 0:
            kids, kfit = apply_elitism(P, fit, kids, kfit, n_elite)
        P, fit = kids, kfit
        best.append(-fit.max())
    return best


if __name__ == "__main__":
    for e in (0, 2, 5):
        res = [run(e, s)[-1] for s in range(5)]
        print(f"elites={e}: mean best Rastrigin = {np.mean(res):.3f}")
