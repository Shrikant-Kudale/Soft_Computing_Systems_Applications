"""Day 23: Simulated Annealing with 2-opt moves and Metropolis acceptance."""
import math
import numpy as np
from aco_vrp import load, manhattan, tour_length


def anneal(D, t0=50.0, t_end=0.01, alpha=0.995, moves_per_t=60, seed=0):
    rng = np.random.default_rng(seed)
    n = len(D)
    cur = list(range(n))
    cur_len = tour_length(cur, D)
    best, best_len = cur[:], cur_len
    T, accepted = t0, 0
    while T > t_end:
        for _ in range(moves_per_t):
            i, j = sorted(rng.choice(np.arange(1, n), 2, replace=False))
            cand = cur[:i] + cur[i:j + 1][::-1] + cur[j + 1:]          # 2-opt reversal
            d = tour_length(cand, D) - cur_len
            if d < 0 or rng.random() < math.exp(-d / T):               # Metropolis criterion
                cur, cur_len = cand, cur_len + d
                accepted += 1
                if cur_len < best_len:
                    best, best_len = cur[:], cur_len
        T *= alpha
    return best, best_len, accepted


if __name__ == "__main__":
    ids, xy = load()
    D = manhattan(xy)
    best, L, acc = anneal(D)
    print(f"SA best length = {L:.1f} m (accepted {acc} moves)")
    print("Route:", " -> ".join(ids[i] for i in best))
