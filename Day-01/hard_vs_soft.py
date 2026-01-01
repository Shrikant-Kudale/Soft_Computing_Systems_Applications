"""Day 01: brittle threshold control vs. fuzzy (soft) control on noisy sensors."""
import csv
from pathlib import Path
import numpy as np

DATA = Path(__file__).parent / "sensor_readings.csv"


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    true_t = np.array([float(r["true_temp_c"]) for r in rows])
    ideal = np.array([float(r["ideal_fan_pct"]) for r in rows])
    return true_t, ideal


def hard_controller(t):
    """Crisp thresholds: any tiny noise near a boundary flips the output."""
    t = np.asarray(t, float)
    return np.where(t >= 28, 100.0, np.where(t >= 24, 50.0, 0.0))


def trap(x, a, b, c, d):
    left = np.where(b > a, (x - a) / (b - a + 1e-12), (x >= a).astype(float))
    right = np.where(d > c, (d - x) / (d - c + 1e-12), (x <= d).astype(float))
    return np.clip(np.minimum(left, right), 0, 1)


def fuzzy_controller(t):
    """Three overlapping sets; weighted average of singleton consequents."""
    t = np.asarray(t, float)
    cool = trap(t, -50, -50, 18, 25)
    warm = trap(t, 20, 25, 27, 32)
    hot = trap(t, 27, 33, 80, 80)
    num = cool * 5 + warm * 50 + hot * 95
    return num / (cool + warm + hot + 1e-12)


def evaluate(noise_sd, true_t, ideal, rng):
    measured = true_t + rng.normal(0, noise_sd, size=true_t.shape)
    mae_h = np.mean(np.abs(hard_controller(measured) - ideal))
    mae_f = np.mean(np.abs(fuzzy_controller(measured) - ideal))
    return mae_h, mae_f


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    true_t, ideal = load()
    print(f"{'noise SD (C)':>12} | {'Hard MAE':>9} | {'Fuzzy MAE':>9}")
    for sd in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
        h, f = evaluate(sd, true_t, ideal, rng)
        print(f"{sd:12.1f} | {h:9.2f} | {f:9.2f}")
    print("\nObservation: the fuzzy controller degrades gracefully as noise grows,")
    print("because partial truth lets neighbouring rules share responsibility.")
