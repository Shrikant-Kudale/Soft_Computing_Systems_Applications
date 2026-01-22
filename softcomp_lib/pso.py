"""Particle Swarm Optimization with inertia decay and constriction-factor variants."""
import numpy as np


def pso(f, bounds, n_particles=40, iters=200, c1=2.0, c2=2.0, w_start=0.9, w_end=0.4,
        constriction=False, v_max_frac=0.2, seed=0, penalty=None):
    """Minimise f over a box. Returns (best_x, best_f, history)."""
    rng = np.random.default_rng(seed)
    b = np.asarray(bounds, float)
    lo, hi = b[:, 0], b[:, 1]
    dim = len(lo)
    vmax = v_max_frac * (hi - lo)
    x = rng.uniform(lo, hi, (n_particles, dim))
    v = rng.uniform(-vmax, vmax, (n_particles, dim))
    obj = (lambda z: f(z) + (penalty(z) if penalty else 0.0))
    fx = np.array([obj(p) for p in x])
    pbest, pbest_f = x.copy(), fx.copy()
    g = int(np.argmin(fx))
    gbest, gbest_f = x[g].copy(), fx[g]
    phi = c1 + c2
    chi = 2.0 / abs(2.0 - phi - np.sqrt(phi ** 2 - 4 * phi)) if (constriction and phi > 4) else 1.0
    hist = []
    for t in range(iters):
        w = 1.0 if constriction else w_start - (w_start - w_end) * t / max(iters - 1, 1)
        r1, r2 = rng.random((n_particles, dim)), rng.random((n_particles, dim))
        v = chi * (w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x))
        v = np.clip(v, -vmax, vmax)
        x = np.clip(x + v, lo, hi)
        fx = np.array([obj(p) for p in x])
        better = fx < pbest_f
        pbest[better], pbest_f[better] = x[better], fx[better]
        g = int(np.argmin(pbest_f))
        if pbest_f[g] < gbest_f:
            gbest, gbest_f = pbest[g].copy(), pbest_f[g]
        hist.append(gbest_f)
    return gbest, float(gbest_f), hist


if __name__ == "__main__":
    sphere = lambda z: float(np.sum(z ** 2))
    x, fx, _ = pso(sphere, [(-5, 5)] * 4)
    print("sphere:", np.round(x, 4), fx)
