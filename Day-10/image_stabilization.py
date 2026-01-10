"""Day 10: gyro-based hand-tremor compensation gain from fuzzy rules."""
import csv
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.fuzzy import MamdaniFIS

HERE = Path(__file__).parent
fis = MamdaniFIS.from_config(HERE / "stabilization_rules.json")


def process(path=HERE / "gyro_samples.csv", exposure_s=1 / 30, window=10):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    omega = np.array([float(r["omega_deg_s"]) for r in rows])
    residual_raw, residual_comp, gains = [], [], []
    for i in range(0, len(omega) - window, window):
        w = omega[i:i + window]
        mag = float(np.abs(w).mean())
        g = fis.evaluate({"omega": min(mag, 10.0), "exposure": exposure_s * 1000})["gain"]
        gains.append(g)
        residual_raw.append(mag * exposure_s)             # blur angle in deg
        residual_comp.append(mag * exposure_s * (1 - g))
    print(f"windows={len(gains)}  mean gain={np.mean(gains):.2f}")
    print(f"mean blur angle  raw={np.mean(residual_raw):.4f} deg   stabilised={np.mean(residual_comp):.4f} deg")
    print(f"blur reduction  = {100 * (1 - np.mean(residual_comp) / np.mean(residual_raw)):.1f}%")


if __name__ == "__main__":
    process()
