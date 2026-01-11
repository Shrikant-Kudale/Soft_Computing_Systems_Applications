"""Day 11: fuzzy ABS on a quarter-car model vs. locked-wheel braking."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.fuzzy import MamdaniFIS

fis = MamdaniFIS.from_config(Path(__file__).parent / "abs_rules.json")

G, R, I, M = 9.81, 0.3, 1.2, 300.0      # gravity, wheel radius, wheel inertia, quarter mass
T_MAX = 1800.0                          # N*m max brake torque


def mu_slip(k):
    return 1.0 * np.sin(1.6 * np.arctan(12.0 * k))


def simulate(v0=27.0, use_abs=True, dt=0.002):
    v, w, p, x, t = v0, v0 / R, 0.0, 0.0, 0.0
    w_prev = w
    while v > 0.5 and t < 15.0:
        slip = max(0.0, (v - w * R) / max(v, 0.1))
        w_acc = (w - w_prev) / dt
        w_prev = w
        if use_abs:
            dp = fis.evaluate({"slip": float(np.clip(slip, 0, 1)),
                               "wheel_acc": float(np.clip(w_acc, -300, 300))})["pressure_rate"]
            p = float(np.clip(p + dp * dt * 6.0, 0.0, 1.0))
        else:
            p = min(1.0, p + 8.0 * dt)
        mu = mu_slip(slip)
        force = mu * M * G
        w = max(0.0, w + dt * (R * force - p * T_MAX) / I)
        v = v - dt * force / M
        x += v * dt
        t += dt
    return x, t


if __name__ == "__main__":
    d_abs, t_abs = simulate(use_abs=True)
    d_lock, t_lock = simulate(use_abs=False)
    print(f"Fuzzy ABS : stopping distance {d_abs:6.1f} m in {t_abs:4.2f} s")
    print(f"No ABS    : stopping distance {d_lock:6.1f} m in {t_lock:4.2f} s")
