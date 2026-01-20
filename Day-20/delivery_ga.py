"""Day 20: last-mile delivery routing (TSP with time windows) using a permutation GA."""
import csv
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.ga import tournament_selection, order_crossover, swap_mutation, inversion_mutation

DATA = Path(__file__).parent / "deliveries.csv"
SPEED_KM_PER_MIN = 0.5            # 30 km/h
LATE_PENALTY = 3.0                # cost units per minute late


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    xy = np.array([[float(r["x_km"]), float(r["y_km"])] for r in rows])
    tw = np.array([[float(r["tw_start_min"]), float(r["tw_end_min"]), float(r["service_min"])] for r in rows])
    names = [r["id"] for r in rows]
    D = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    return names, D, tw


def evaluate(route, D, tw):
    """route: permutation of customer indices 1..n-1; depot is 0. Returns (cost, km, late_min)."""
    t, km, late, cur = 0.0, 0.0, 0.0, 0
    for c in route:
        km += D[cur, c]
        t += D[cur, c] / SPEED_KM_PER_MIN
        t = max(t, tw[c, 0])                 # wait if early
        late += max(0.0, t - tw[c, 1])
        t += tw[c, 2]
        cur = c
    km += D[cur, 0]
    return km + LATE_PENALTY * late, km, late


def nearest_neighbour(D):
    left, cur, route = set(range(1, len(D))), 0, []
    while left:
        nxt = min(left, key=lambda j: D[cur, j])
        route.append(nxt)
        left.remove(nxt)
        cur = nxt
    return np.array(route)


def ga(D, tw, pop=120, gens=400, seed=0, n_elite=3):
    rng = np.random.default_rng(seed)
    n = len(D) - 1
    P = np.array([rng.permutation(np.arange(1, n + 1)) for _ in range(pop)])
    P[0] = nearest_neighbour(D)
    cost = np.array([evaluate(r, D, tw)[0] for r in P])
    for g in range(gens):
        idx = tournament_selection(-cost, pop, rng, 4)
        kids = []
        for i in range(0, pop, 2):
            a, b = order_crossover(P[idx[i]] - 1, P[idx[(i + 1) % pop]] - 1, rng)
            kids += [inversion_mutation(swap_mutation(a, rng, 0.3), rng, 0.2) + 1,
                     inversion_mutation(swap_mutation(b, rng, 0.3), rng, 0.2) + 1]
        kids = np.array(kids[:pop])
        kcost = np.array([evaluate(r, D, tw)[0] for r in kids])
        elite = np.argsort(cost)[:n_elite]
        worst = np.argsort(-kcost)[:n_elite]
        kids[worst], kcost[worst] = P[elite], cost[elite]
        P, cost = kids, kcost
    b = int(np.argmin(cost))
    return P[b], cost[b]


if __name__ == "__main__":
    names, D, tw = load()
    nn = nearest_neighbour(D)
    c0, km0, l0 = evaluate(nn, D, tw)
    route, c1 = ga(D, tw)
    c1, km1, l1 = evaluate(route, D, tw)
    print(f"Nearest neighbour: cost={c0:7.1f}  distance={km0:6.1f} km  late={l0:6.1f} min")
    print(f"Genetic algorithm: cost={c1:7.1f}  distance={km1:6.1f} km  late={l1:6.1f} min")
    print("Best route:", " -> ".join(["DEPOT"] + [names[i] for i in route] + ["DEPOT"]))
