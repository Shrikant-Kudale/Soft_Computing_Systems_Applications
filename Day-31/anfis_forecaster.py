"""Day 31: ANFIS solar and load forecasters trained on campus history."""
import csv
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.anfis import ANFIS

HERE = Path(__file__).parent


def load_history():
    with open(HERE / "campus_history.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    A = lambda k: np.array([float(r[k]) for r in rows])
    return A("hour"), A("cloud_cover"), A("temp_c"), A("solar_kw"), A("load_kw")


def train_forecasters(epochs=8):
    hour, cloud, temp, solar, load = load_history()
    pv = ANFIS(2, 4, [0, 0], [23, 1])
    pv.fit(np.column_stack([hour, cloud]), solar, epochs=epochs, verbose=False)
    ld = ANFIS(2, 4, [0, 15], [23, 40])
    ld.fit(np.column_stack([hour, temp]), load, epochs=epochs, verbose=False)
    return pv, ld


def forecast_day(pv, ld, cloud, temp):
    hours = np.arange(24)
    p = np.maximum(pv.predict(np.column_stack([hours, cloud])), 0.0)
    l = np.maximum(ld.predict(np.column_stack([hours, temp])), 0.0)
    return p, l


if __name__ == "__main__":
    pv, ld = train_forecasters()
    hour, cloud, temp, solar, load = load_history()
    print("PV RMSE  :", round(pv.rmse(np.column_stack([hour, cloud]), solar), 2), "kW")
    print("Load RMSE:", round(ld.rmse(np.column_stack([hour, temp]), load), 2), "kW")
