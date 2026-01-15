"""Day 15: label-free customer lifestyle/spending segmentation with a SOM."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from som import SOM

DATA = Path(__file__).parent / "customers.csv"
FEATURES = ["age", "monthly_spend", "online_ratio", "visits_per_month", "avg_basket"]


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, np.array([[float(r[k]) for k in FEATURES] for r in rows])


if __name__ == "__main__":
    rows, X = load()
    lo, hi = X.min(axis=0), X.max(axis=0)
    Z = (X - lo) / (hi - lo + 1e-12)
    som = SOM(6, 6, Z.shape[1], seed=4).fit(Z, epochs=80)
    print("quantization error:", round(som.quantization_error(Z), 4))
    U = som.u_matrix()
    print("\nU-Matrix (high = cluster border):")
    for r in range(U.shape[0]):
        print(" ".join(f"{v:4.2f}" for v in U[r]))
    cells = defaultdict(list)
    for i, z in enumerate(Z):
        cells[som.bmu(z)].append(i)
    print("\nOccupied map cells:", len(cells))
    # simple unsupervised grouping: cut the U-matrix borders with a threshold
    thr = np.median(U) * 1.2
    print(f"Border threshold = {thr:.3f}")
    for cell, idx in sorted(cells.items()):
        mean = X[idx].mean(axis=0)
        print(f"cell {cell}: n={len(idx):3d} age={mean[0]:4.1f} spend={mean[1]:7.1f} online={mean[2]:.2f} visits={mean[3]:4.1f}")
    try:
        import matplotlib.pyplot as plt
        plt.imshow(U, cmap="viridis"); plt.colorbar(); plt.title("U-Matrix")
        plt.savefig(Path(__file__).parent / "u_matrix.png", dpi=120)
    except ImportError:
        pass
