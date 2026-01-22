"""Day 22: compare inertia-decay PSO and constriction PSO on multi-modal functions."""
import numpy as np
from pso import pso
from benchmarks import SUITE

if __name__ == "__main__":
    print(f"{'function':<12}{'variant':<14}{'mean best':>12}{'std':>10}")
    for name, (f, b) in SUITE.items():
        for label, kw in [("inertia decay", dict(constriction=False)),
                          ("constriction", dict(constriction=True, c1=2.05, c2=2.05)),
                          ("c1=c2=0.5", dict(c1=0.5, c2=0.5))]:
            res = [pso(f, b, seed=s, **kw)[1] for s in range(10)]
            print(f"{name:<12}{label:<14}{np.mean(res):12.5f}{np.std(res):10.5f}")
    x, fx, _ = pso(SUITE["himmelblau"][0], SUITE["himmelblau"][1], seed=3)
    print("Himmelblau minimum found at", np.round(x, 3), "f =", round(fx, 6))
