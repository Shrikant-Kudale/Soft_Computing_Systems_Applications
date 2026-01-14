"""Day 14: hourly electricity load forecasting with an RBFN."""
import csv
from pathlib import Path
import numpy as np
from rbfn import RBFN

DATA = Path(__file__).parent / "hourly_load.csv"


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return (np.array([float(r["hour"]) for r in rows]), np.array([float(r["dow"]) for r in rows]),
            np.array([float(r["temp_c"]) for r in rows]), np.array([float(r["load_mw"]) for r in rows]))


def features(hour, dow, temp, load_mw):
    lag24 = np.roll(load_mw, 24)
    return np.column_stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                            (dow >= 5).astype(float), (temp - 25) / 10, (lag24 - 60) / 20])


if __name__ == "__main__":
    hour, dow, temp, y = load()
    X = features(hour, dow, temp, y)[24:]
    y = y[24:]
    split = len(y) - 7 * 24
    for k in (10, 25, 50):
        m = RBFN(k).fit(X[:split], y[:split])
        pred = m.predict(X[split:])
        mape = np.mean(np.abs(pred - y[split:]) / y[split:]) * 100
        print(f"K={k:3d}  MAPE on last 7 days = {mape:5.2f}%   RMSE = {np.sqrt(np.mean((pred - y[split:]) ** 2)):.2f} MW")
