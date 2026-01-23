"""Day 23: a new rush order arrives mid-shift; warm-start ACO to re-plan quickly."""
import numpy as np
from aco_vrp import ACO, load, manhattan, tour_length

if __name__ == "__main__":
    ids, xy = load()
    D = manhattan(xy)
    aco = ACO(D, seed=1)
    best, L, _ = aco.run(100)
    print(f"Initial plan: {L:.1f} m over {len(ids)} stops")

    new_xy = np.vstack([xy, [xy[:, 0].mean() + 3, xy[:, 1].mean() - 2]])
    ids2 = ids + ["RUSH-1"]
    D2 = manhattan(new_xy)
    warm = ACO(D2, seed=2)
    n = len(D)
    warm.tau[:n, :n] = aco.tau * 0.5                  # keep half of the learned pheromone
    cold = ACO(D2, seed=2)
    wb, wl, wh = warm.run(30)
    cb, cl, ch = cold.run(30)
    print(f"Warm-started ACO after 30 iterations: {wl:.1f} m")
    print(f"Cold-started ACO after 30 iterations: {cl:.1f} m")
    print("New route:", " -> ".join(ids2[i] for i in wb))
