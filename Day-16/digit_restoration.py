"""Day 16: restoring noisy 7x5 digit bitmaps with a Hopfield memory."""
import json
from pathlib import Path
import numpy as np
from hopfield import Hopfield, add_noise

DIGITS = json.load(open(Path(__file__).parent / "digit_bitmaps.json"))


def to_vec(rows):
    return np.array([1.0 if ch == "#" else -1.0 for r in rows for ch in r])


def show(v, title=""):
    print(title)
    for r in range(7):
        print("  " + "".join("#" if v[r * 5 + c] > 0 else "." for c in range(5)))


if __name__ == "__main__":
    labels = list(DIGITS)
    P = np.array([to_vec(DIGITS[k]) for k in labels])
    net = Hopfield(35).store(P)
    for noise in (0.1, 0.2, 0.3):
        ok = 0
        for k, p in zip(labels, P):
            for seed in range(20):
                out, _ = net.recall(add_noise(p, noise, seed), seed=seed)
                ok += int(np.array_equal(out, p))
        print(f"noise={noise:.0%}: exact recovery {ok}/{20 * len(labels)}")
    noisy = add_noise(P[1], 0.15, seed=5)
    show(noisy, f"\nNoisy '{labels[1]}':")
    out, tr = net.recall(noisy)
    show(out, f"Restored (energy {tr[0]:.2f} -> {tr[-1]:.2f}):")
