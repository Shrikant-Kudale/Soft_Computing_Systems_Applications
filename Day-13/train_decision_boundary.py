"""Day 13: learn the non-linear two-moons decision boundary."""
import csv
from pathlib import Path
import numpy as np
from mlp import MLP

DATA = Path(__file__).parent / "moons.csv"


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r["x1"]), float(r["x2"])] for r in rows])
    y = np.array([[float(r["label"])] for r in rows])
    return X, y


if __name__ == "__main__":
    X, y = load()
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    cut = int(0.75 * len(X))
    tr, te = idx[:cut], idx[cut:]
    net = MLP([2, 12, 8, 1], lr=0.2, momentum=0.9, seed=2)
    net.fit(X[tr], y[tr], epochs=3000, verbose=1000)
    print("train acc:", float((net.predict(X[tr]) == y[tr]).mean()))
    print("test  acc:", float((net.predict(X[te]) == y[te]).mean()))
    try:
        import matplotlib.pyplot as plt
        gx, gy = np.meshgrid(np.linspace(-2, 3, 200), np.linspace(-1.5, 2, 200))
        zz = net.forward(np.c_[gx.ravel(), gy.ravel()])[-1].reshape(gx.shape)
        plt.contourf(gx, gy, zz, levels=20, cmap="RdBu", alpha=0.6)
        plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdBu", edgecolors="k", s=18)
        plt.title("MLP decision boundary (two moons)")
        plt.savefig(Path(__file__).parent / "decision_boundary.png", dpi=120)
    except ImportError:
        print("matplotlib not installed; skipping plot")
