"""Day 25: forecast PV output from (hour, cloud cover) with ANFIS."""
import csv
from pathlib import Path
import numpy as np
from anfis import ANFIS

DATA = Path(__file__).parent / "solar_samples.csv"


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r["hour"]), float(r["cloud_cover"])] for r in rows])
    y = np.array([float(r["solar_kw"]) for r in rows])
    return X, y


if __name__ == "__main__":
    X, y = load()
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(X))
    cut = int(0.8 * len(X))
    tr, te = idx[:cut], idx[cut:]
    model = ANFIS(2, 4, X.min(axis=0), X.max(axis=0))
    print(f"baseline (predict zero) test RMSE = {float(np.sqrt(np.mean(y[te] ** 2))):.3f} kW")
    model.fit(X[tr], y[tr], epochs=15, verbose=False)
    print(f"ANFIS train RMSE = {model.rmse(X[tr], y[tr]):.3f} kW   test RMSE = {model.rmse(X[te], y[te]):.3f} kW")
    for h, c in [(12, 0.0), (12, 0.8), (8, 0.2), (17, 0.5)]:
        print(f"hour={h:2d} cloud={c:.1f} -> {model.predict([[h, c]])[0]:.2f} kW")
