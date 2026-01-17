"""Day 17: ART1 binary clustering with a vigilance parameter."""
import csv
from pathlib import Path
import numpy as np


class ART1:
    def __init__(self, vigilance=0.7, beta=1.0, max_clusters=50):
        self.rho, self.beta, self.max_clusters = vigilance, beta, max_clusters
        self.W = []

    def present(self, I):
        I = np.asarray(I, int)
        order = np.argsort([-(np.minimum(I, w).sum() / (self.beta + w.sum())) for w in self.W]) if self.W else []
        for j in order:
            match = np.minimum(I, self.W[j]).sum() / max(I.sum(), 1)
            if match >= self.rho:                      # resonance
                self.W[j] = np.minimum(I, self.W[j])   # fast learning
                return int(j)
        if len(self.W) < self.max_clusters:            # plasticity: new category
            self.W.append(I.copy())
            return len(self.W) - 1
        return -1

    def fit(self, data, epochs=3):
        labels = []
        for _ in range(epochs):
            labels = [self.present(x) for x in data]
        return labels


def load(path=Path(__file__).parent / "grocery_baskets.csv"):
    with open(path, newline="") as f:
        r = csv.reader(f)
        items = next(r)[1:]
        rows = [(row[0], [int(v) for v in row[1:]]) for row in r]
    return items, [n for n, _ in rows], np.array([v for _, v in rows])


if __name__ == "__main__":
    items, names, X = load()
    for rho in (0.3, 0.5, 0.7, 0.9):
        art = ART1(rho)
        labels = art.fit(X)
        print(f"vigilance={rho}: clusters={len(art.W)}")
    art = ART1(0.6)
    labels = art.fit(X)
    for j, w in enumerate(art.W):
        members = [names[i] for i, l in enumerate(labels) if l == j]
        print(f"  cluster {j}: prototype={[items[k] for k in np.where(w == 1)[0]]}  shoppers={members}")
