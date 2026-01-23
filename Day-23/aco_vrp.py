"""Day 23: Ant Colony Optimization for warehouse picking routes (Manhattan distances)."""
import csv
from pathlib import Path
import numpy as np

DATA = Path(__file__).parent / "warehouse_picks.csv"


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    xy = np.array([[float(r["x"]), float(r["y"])] for r in rows])
    return ids, xy


def manhattan(xy):
    return np.abs(xy[:, None, :] - xy[None, :, :]).sum(axis=2)


def tour_length(tour, D):
    return float(sum(D[a, b] for a, b in zip(tour, tour[1:] + tour[:1])))


class ACO:
    def __init__(self, D, ants=20, alpha=1.0, beta=3.0, rho=0.4, Q=100.0, seed=0):
        self.D, self.n = D, len(D)
        self.alpha, self.beta, self.rho, self.Q = alpha, beta, rho, Q
        self.ants = ants
        self.rng = np.random.default_rng(seed)
        self.tau = np.ones((self.n, self.n))
        self.eta = 1.0 / (D + np.eye(self.n) + 1e-6)

    def construct(self):
        tour = [0]
        left = set(range(1, self.n))
        while left:
            i = tour[-1]
            cand = np.array(sorted(left))
            p = (self.tau[i, cand] ** self.alpha) * (self.eta[i, cand] ** self.beta)
            nxt = int(self.rng.choice(cand, p=p / p.sum()))
            tour.append(nxt)
            left.remove(nxt)
        return tour

    def run(self, iters=100, elitist=True):
        best, best_len, hist = None, np.inf, []
        for _ in range(iters):
            tours = [self.construct() for _ in range(self.ants)]
            lens = [tour_length(t, self.D) for t in tours]
            self.tau *= (1 - self.rho)                               # evaporation
            for t, L in zip(tours, lens):                            # deposition
                for a, b in zip(t, t[1:] + t[:1]):
                    self.tau[a, b] += self.Q / L
                    self.tau[b, a] += self.Q / L
            k = int(np.argmin(lens))
            if lens[k] < best_len:
                best, best_len = tours[k], lens[k]
            if elitist:
                for a, b in zip(best, best[1:] + best[:1]):
                    self.tau[a, b] += 2 * self.Q / best_len
                    self.tau[b, a] += 2 * self.Q / best_len
            hist.append(best_len)
        return best, best_len, hist


if __name__ == "__main__":
    ids, xy = load()
    D = manhattan(xy)
    base = tour_length(list(range(len(ids))), D)
    best, L, hist = ACO(D).run(150)
    print(f"Pick-list order length: {base:.1f} m   ACO: {L:.1f} m  ({100 * (1 - L / base):.1f}% shorter)")
    print("Route:", " -> ".join(ids[i] for i in best))
